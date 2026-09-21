"""Fail-closed authorization for policy control-plane operations."""

from __future__ import annotations

from typing import Literal

from app.policies.models import PolicyAdminPrincipal


PolicyOperation = Literal["upload", "parse", "index", "compile", "review", "activate", "read_status"]


class PolicyAccessDenied(PermissionError):
    pass


_PERMISSIONS: dict[str, frozenset[PolicyOperation]] = {
    "policy_ingestor": frozenset({"upload", "parse", "index", "compile", "read_status"}),
    "policy_reviewer": frozenset({"review", "read_status"}),
    "policy_admin": frozenset({"activate", "read_status"}),
}


def require_policy_access(principal: PolicyAdminPrincipal, operation: PolicyOperation) -> None:
    if not principal.is_authorized:
        raise PolicyAccessDenied("Verified policy authorization is required")
    permitted: set[PolicyOperation] = set()
    for role in principal.roles:
        permitted.update(_PERMISSIONS.get(role, frozenset()))
    if operation not in permitted:
        raise PolicyAccessDenied(f"Policy operation is not permitted: {operation}")
