"""Fail-closed OIDC discovery, JWKS, JWT, tenant, and MFA verification."""

from __future__ import annotations

import asyncio
import hmac
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlparse

import httpx
from jose import JWTError, jwt
from pydantic import ValidationError

from app.auth.models import AuthenticatedPrincipal
from app.core.config import Settings, settings


class TokenVerificationError(PermissionError):
    """Raised when a bearer token cannot establish a trusted principal."""


class IdentityProviderUnavailable(TokenVerificationError):
    """Raised when trusted OIDC metadata cannot currently be obtained."""


def _csv_values(value: str) -> tuple[str, ...]:
    return tuple(dict.fromkeys(item.strip() for item in value.split(",") if item.strip()))


@dataclass(frozen=True, slots=True)
class OidcVerifierConfig:
    issuer: str
    discovery_url: str
    audience: str
    algorithms: tuple[str, ...]
    authorized_parties: tuple[str, ...]
    roles_claim: str
    department_claim: str
    tenant_claim: str
    required_tenant: str
    require_mfa: bool
    mfa_amr_values: tuple[str, ...]
    accepted_acr_values: tuple[str, ...]
    timeout_seconds: int
    jwks_cache_seconds: int
    clock_skew_seconds: int

    @classmethod
    def from_settings(cls, configured: Settings = settings) -> "OidcVerifierConfig":
        issuer = configured.OIDC_ISSUER_URL.rstrip("/")
        return cls(
            issuer=issuer,
            discovery_url=(
                configured.OIDC_DISCOVERY_URL
                or f"{issuer}/.well-known/openid-configuration"
            ),
            audience=configured.OIDC_AUDIENCE,
            algorithms=_csv_values(configured.OIDC_ALLOWED_ALGORITHMS),
            authorized_parties=_csv_values(
                configured.OIDC_ALLOWED_AUTHORIZED_PARTIES
            ),
            roles_claim=configured.OIDC_ROLES_CLAIM,
            department_claim=configured.OIDC_DEPARTMENT_CLAIM,
            tenant_claim=configured.OIDC_TENANT_CLAIM,
            required_tenant=configured.OIDC_REQUIRED_TENANT,
            require_mfa=configured.OIDC_REQUIRE_MFA,
            mfa_amr_values=_csv_values(configured.OIDC_MFA_AMR_VALUES),
            accepted_acr_values=_csv_values(configured.OIDC_ACCEPTED_ACR_VALUES),
            timeout_seconds=configured.OIDC_HTTP_TIMEOUT_SECONDS,
            jwks_cache_seconds=configured.OIDC_JWKS_CACHE_SECONDS,
            clock_skew_seconds=configured.OIDC_CLOCK_SKEW_SECONDS,
        )


class OidcTokenVerifier:
    """Validate access tokens against one configured institutional issuer."""

    def __init__(
        self,
        config: OidcVerifierConfig,
        *,
        http_client: httpx.AsyncClient | None = None,
        monotonic: Callable[[], float] = time.monotonic,
        wall_clock: Callable[[], float] = time.time,
    ) -> None:
        self._require_https_url(config.issuer, "issuer")
        self._require_https_url(config.discovery_url, "discovery URL")
        self._config = config
        self._http_client = http_client
        self._monotonic = monotonic
        self._wall_clock = wall_clock
        self._jwks: tuple[Mapping[str, Any], ...] = ()
        self._jwks_expires_at = 0.0
        self._cache_lock = asyncio.Lock()

    async def _get_json(self, url: str) -> Mapping[str, Any]:
        try:
            if self._http_client is not None:
                response = await self._http_client.get(url)
            else:
                async with httpx.AsyncClient(
                    timeout=self._config.timeout_seconds,
                    follow_redirects=False,
                ) as client:
                    response = await client.get(url)
            response.raise_for_status()
            if len(response.content) > 1_048_576:
                raise TokenVerificationError("OIDC metadata response is too large")
            payload = response.json()
        except asyncio.CancelledError:
            raise
        except TokenVerificationError:
            raise
        except (httpx.HTTPError, ValueError, TypeError) as exc:
            raise IdentityProviderUnavailable(
                "OIDC metadata could not be obtained"
            ) from exc
        if not isinstance(payload, Mapping):
            raise TokenVerificationError("OIDC metadata must be a JSON object")
        return payload

    @staticmethod
    def _require_https_url(value: object, name: str) -> str:
        if not isinstance(value, str):
            raise TokenVerificationError(f"OIDC {name} is missing")
        parsed = urlparse(value)
        if parsed.scheme != "https" or not parsed.netloc or parsed.fragment:
            raise TokenVerificationError(f"OIDC {name} must be a complete HTTPS URL")
        return value

    async def _refresh_jwks(self) -> tuple[Mapping[str, Any], ...]:
        metadata = await self._get_json(self._config.discovery_url)
        discovered_issuer = metadata.get("issuer")
        if not isinstance(discovered_issuer, str) or not hmac.compare_digest(
            discovered_issuer, self._config.issuer
        ):
            raise TokenVerificationError("OIDC discovery issuer does not match configuration")
        jwks_uri = self._require_https_url(metadata.get("jwks_uri"), "jwks_uri")
        payload = await self._get_json(jwks_uri)
        raw_keys = payload.get("keys")
        if not isinstance(raw_keys, list) or not raw_keys or len(raw_keys) > 100:
            raise TokenVerificationError("OIDC JWKS contains no acceptable keys")
        keys = tuple(key for key in raw_keys if isinstance(key, Mapping))
        if len(keys) != len(raw_keys):
            raise TokenVerificationError("OIDC JWKS contains malformed keys")
        self._jwks = keys
        self._jwks_expires_at = (
            self._monotonic() + self._config.jwks_cache_seconds
        )
        return keys

    async def _keys(self, *, force_refresh: bool = False) -> tuple[Mapping[str, Any], ...]:
        if (
            not force_refresh
            and self._jwks
            and self._monotonic() < self._jwks_expires_at
        ):
            return self._jwks
        async with self._cache_lock:
            if (
                not force_refresh
                and self._jwks
                and self._monotonic() < self._jwks_expires_at
            ):
                return self._jwks
            return await self._refresh_jwks()

    @staticmethod
    def _matching_key(
        keys: tuple[Mapping[str, Any], ...], kid: str, algorithm: str
    ) -> Mapping[str, Any] | None:
        matches = [
            key
            for key in keys
            if key.get("kid") == kid
            and key.get("use", "sig") == "sig"
            and key.get("alg", algorithm) == algorithm
            and key.get("kty") == ("RSA" if algorithm.startswith("RS") else "EC")
            and (
                "key_ops" not in key
                or (
                    isinstance(key.get("key_ops"), list)
                    and "verify" in key.get("key_ops", [])
                )
            )
        ]
        if len(matches) != 1:
            return None
        return matches[0]

    def _validate_authorized_party(self, claims: Mapping[str, Any]) -> None:
        audience = claims.get("aud")
        azp = claims.get("azp")
        if isinstance(audience, list) and len(audience) > 1 and not azp:
            raise TokenVerificationError("Multi-audience token requires an authorized party")
        if azp is None:
            return
        if not isinstance(azp, str) or not self._config.authorized_parties:
            raise TokenVerificationError("Token authorized party is not trusted")
        if not any(
            hmac.compare_digest(azp, accepted)
            for accepted in self._config.authorized_parties
        ):
            raise TokenVerificationError("Token authorized party is not trusted")

    def _principal(self, claims: Mapping[str, Any]) -> AuthenticatedPrincipal:
        roles = claims.get(self._config.roles_claim)
        department = claims.get(self._config.department_claim)
        tenant = claims.get(self._config.tenant_claim)
        subject = claims.get("sub")
        amr = claims.get("amr", [])
        acr = claims.get("acr")

        if not isinstance(roles, list) or not roles or not all(
            isinstance(role, str) and role.strip() for role in roles
        ):
            raise TokenVerificationError("Token roles claim is invalid")
        if not isinstance(department, str) or not department.strip():
            raise TokenVerificationError("Token department claim is invalid")
        if not isinstance(tenant, str) or not hmac.compare_digest(
            tenant, self._config.required_tenant
        ):
            raise TokenVerificationError("Token tenant is not authorized")
        if not isinstance(subject, str) or not subject.strip():
            raise TokenVerificationError("Token subject is invalid")
        if not isinstance(amr, list) or not all(isinstance(item, str) for item in amr):
            raise TokenVerificationError("Token authentication methods are invalid")
        if acr is not None and not isinstance(acr, str):
            raise TokenVerificationError("Token assurance context is invalid")

        if self._config.require_mfa:
            amr_ok = any(item in self._config.mfa_amr_values for item in amr)
            acr_ok = isinstance(acr, str) and acr in self._config.accepted_acr_values
            if not (amr_ok or acr_ok):
                raise TokenVerificationError("Token does not prove required MFA")

        issued_at = claims.get("iat")
        if not isinstance(issued_at, int) or issued_at > (
            self._wall_clock() + self._config.clock_skew_seconds
        ):
            raise TokenVerificationError("Token issued-at claim is invalid")

        try:
            return AuthenticatedPrincipal(
                subject=subject,
                issuer=self._config.issuer,
                tenant_id=tenant,
                roles=tuple(roles),
                department=department,
                authentication_methods=tuple(amr),
                assurance_context=acr,
            )
        except ValidationError as exc:
            raise TokenVerificationError("Verified identity claims are malformed") from exc

    async def verify(self, token: str) -> AuthenticatedPrincipal:
        """Return a principal only after signature and every access claim pass."""
        if not token or len(token) > 16_384:
            raise TokenVerificationError("Bearer token is missing or oversized")
        try:
            header = jwt.get_unverified_header(token)
        except JWTError as exc:
            raise TokenVerificationError("Bearer token header is invalid") from exc
        algorithm = header.get("alg")
        kid = header.get("kid")
        token_type = header.get("typ")
        if algorithm not in self._config.algorithms:
            raise TokenVerificationError("Bearer token algorithm is not allowed")
        if not isinstance(kid, str) or not kid.strip():
            raise TokenVerificationError("Bearer token key identifier is missing")
        if token_type is not None and token_type not in {"JWT", "at+jwt"}:
            raise TokenVerificationError("Bearer token type is not accepted")

        keys = await self._keys()
        key = self._matching_key(keys, kid, algorithm)
        if key is None:
            keys = await self._keys(force_refresh=True)
            key = self._matching_key(keys, kid, algorithm)
        if key is None:
            raise TokenVerificationError("Bearer token signing key is not trusted")

        try:
            claims = jwt.decode(
                token,
                key,
                algorithms=list(self._config.algorithms),
                audience=self._config.audience,
                issuer=self._config.issuer,
                options={
                    "require_aud": True,
                    "require_exp": True,
                    "require_iat": True,
                    "require_iss": True,
                    "require_sub": True,
                    "verify_at_hash": False,
                    "leeway": self._config.clock_skew_seconds,
                },
            )
        except (JWTError, ValueError, TypeError) as exc:
            raise TokenVerificationError("Bearer token verification failed") from exc
        if not isinstance(claims, Mapping):
            raise TokenVerificationError("Bearer token claims are malformed")
        self._validate_authorized_party(claims)
        return self._principal(claims)
