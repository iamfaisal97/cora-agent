import base64
import time

import httpx
import pytest
from cryptography.hazmat.primitives.asymmetric import rsa
from jose import jwt

from app.auth.oidc import (
    OidcTokenVerifier,
    OidcVerifierConfig,
    TokenVerificationError,
)


ISSUER = "https://identity.example/realms/cora"
JWKS_URI = "https://identity.example/realms/cora/keys"
AUDIENCE = "cora-api"


def _b64uint(value: int) -> str:
    raw = value.to_bytes((value.bit_length() + 7) // 8, "big")
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


@pytest.fixture(scope="module")
def signing_material():
    private_key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    public = private_key.public_key().public_numbers()
    jwk = {
        "kty": "RSA",
        "kid": "test-key-1",
        "use": "sig",
        "alg": "RS256",
        "n": _b64uint(public.n),
        "e": _b64uint(public.e),
    }
    return private_key, jwk


def _config(**overrides) -> OidcVerifierConfig:
    values = {
        "issuer": ISSUER,
        "discovery_url": f"{ISSUER}/.well-known/openid-configuration",
        "audience": AUDIENCE,
        "algorithms": ("RS256",),
        "authorized_parties": (),
        "roles_claim": "roles",
        "department_claim": "department",
        "tenant_claim": "tenant_id",
        "required_tenant": "institution-tenant",
        "require_mfa": True,
        "mfa_amr_values": ("mfa",),
        "accepted_acr_values": (),
        "timeout_seconds": 5,
        "jwks_cache_seconds": 300,
        "clock_skew_seconds": 30,
    }
    values.update(overrides)
    return OidcVerifierConfig(**values)


def _token(private_key, **claim_overrides) -> str:
    now = int(time.time())
    claims = {
        "iss": ISSUER,
        "sub": "user-123",
        "aud": AUDIENCE,
        "iat": now,
        "nbf": now - 1,
        "exp": now + 300,
        "roles": ["legal"],
        "department": "Legal",
        "tenant_id": "institution-tenant",
        "amr": ["pwd", "mfa"],
    }
    claims.update(claim_overrides)
    return jwt.encode(
        claims,
        private_key,
        algorithm="RS256",
        headers={"kid": "test-key-1", "typ": "at+jwt"},
    )


def _transport(jwk, calls: list[str] | None = None) -> httpx.MockTransport:
    async def handler(request: httpx.Request) -> httpx.Response:
        if calls is not None:
            calls.append(str(request.url))
        if str(request.url).endswith("openid-configuration"):
            return httpx.Response(
                200,
                json={"issuer": ISSUER, "jwks_uri": JWKS_URI},
            )
        if str(request.url) == JWKS_URI:
            return httpx.Response(200, json={"keys": [jwk]})
        return httpx.Response(404)

    return httpx.MockTransport(handler)


@pytest.mark.asyncio
async def test_valid_oidc_token_constructs_minimized_principal(signing_material):
    private_key, jwk = signing_material
    async with httpx.AsyncClient(transport=_transport(jwk)) as client:
        verifier = OidcTokenVerifier(_config(), http_client=client)
        principal = await verifier.verify(_token(private_key))

    assert principal.subject == "user-123"
    assert principal.tenant_id == "institution-tenant"
    assert principal.roles == ("legal",)
    assert principal.department == "Legal"
    context = principal.to_user_context()
    assert context.is_authorized is True
    assert context.tenant_id == "institution-tenant"
    assert context.access_scope is None


@pytest.mark.asyncio
async def test_discovery_and_jwks_are_cached(signing_material):
    private_key, jwk = signing_material
    calls: list[str] = []
    async with httpx.AsyncClient(transport=_transport(jwk, calls)) as client:
        verifier = OidcTokenVerifier(_config(), http_client=client)
        await verifier.verify(_token(private_key))
        await verifier.verify(_token(private_key))

    assert calls.count(f"{ISSUER}/.well-known/openid-configuration") == 1
    assert calls.count(JWKS_URI) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("claim_overrides", "message"),
    [
        ({"iss": "https://attacker.example"}, "verification failed"),
        ({"aud": "another-api"}, "verification failed"),
        ({"tenant_id": "another-tenant"}, "tenant is not authorized"),
        ({"amr": ["pwd"]}, "required MFA"),
        ({"roles": []}, "roles claim"),
        ({"department": ""}, "department claim"),
    ],
)
async def test_invalid_identity_claims_fail_closed(
    signing_material, claim_overrides, message
):
    private_key, jwk = signing_material
    async with httpx.AsyncClient(transport=_transport(jwk)) as client:
        verifier = OidcTokenVerifier(_config(), http_client=client)
        with pytest.raises(TokenVerificationError, match=message):
            await verifier.verify(_token(private_key, **claim_overrides))


@pytest.mark.asyncio
async def test_untrusted_algorithm_is_rejected_before_network(signing_material):
    private_key, jwk = signing_material
    calls: list[str] = []
    token = jwt.encode(
        {"sub": "user-123"},
        "symmetric-secret-with-at-least-thirty-two-bytes",
        algorithm="HS256",
        headers={"kid": "test-key-1"},
    )
    async with httpx.AsyncClient(transport=_transport(jwk, calls)) as client:
        verifier = OidcTokenVerifier(_config(), http_client=client)
        with pytest.raises(TokenVerificationError, match="algorithm"):
            await verifier.verify(token)

    assert calls == []


@pytest.mark.asyncio
async def test_discovery_issuer_mismatch_fails_closed(signing_material):
    private_key, jwk = signing_material

    async def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"issuer": "https://attacker.example", "jwks_uri": JWKS_URI},
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        verifier = OidcTokenVerifier(_config(), http_client=client)
        with pytest.raises(TokenVerificationError, match="issuer does not match"):
            await verifier.verify(_token(private_key))


@pytest.mark.asyncio
async def test_expired_token_is_rejected(signing_material):
    private_key, jwk = signing_material
    async with httpx.AsyncClient(transport=_transport(jwk)) as client:
        verifier = OidcTokenVerifier(_config(clock_skew_seconds=0), http_client=client)
        with pytest.raises(TokenVerificationError, match="verification failed"):
            await verifier.verify(_token(private_key, exp=int(time.time()) - 1))


@pytest.mark.asyncio
async def test_authorized_party_is_required_when_present(signing_material):
    private_key, jwk = signing_material
    async with httpx.AsyncClient(transport=_transport(jwk)) as client:
        verifier = OidcTokenVerifier(
            _config(authorized_parties=("cora-web",)), http_client=client
        )
        accepted = await verifier.verify(_token(private_key, azp="cora-web"))
        assert accepted.subject == "user-123"
        with pytest.raises(TokenVerificationError, match="authorized party"):
            await verifier.verify(_token(private_key, azp="other-client"))
