"""Layer 2 authentication and trusted-principal construction."""

from app.auth.models import AuthenticatedPrincipal
from app.auth.oidc import OidcTokenVerifier, TokenVerificationError

__all__ = [
    "AuthenticatedPrincipal",
    "OidcTokenVerifier",
    "TokenVerificationError",
]
