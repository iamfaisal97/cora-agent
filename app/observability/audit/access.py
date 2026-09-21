"""Fail-closed authorization policy for protected audit operations."""

from __future__ import annotations

from app.observability.audit.models import (
    AuditAccessOperation,
    AuditPrincipal,
)


class AuditAccessDenied(PermissionError):
    """Raised before any protected audit read or state transition."""


_ROLE_PERMISSIONS: dict[str, frozenset[AuditAccessOperation]] = {
    "audit_reader": frozenset({"read_events"}),
    "audit_exporter": frozenset(
        {"read_events", "export_bundle", "archive_bundle"}
    ),
    "audit_reviewer": frozenset(
        {
            "read_events",
            "read_artifacts",
            "assign_review",
            "decide_review",
            "resume_workflow",
        }
    ),
    "audit_admin": frozenset(
        {
            "read_events",
            "read_artifacts",
            "export_bundle",
            "assign_review",
            "decide_review",
            "resume_workflow",
            "archive_bundle",
            "verify_recovery",
        }
    ),
}


def require_audit_access(
    principal: AuditPrincipal,
    operation: AuditAccessOperation,
) -> None:
    """Authorize one operation without deriving or widening caller roles."""
    if not principal.is_authorized:
        raise AuditAccessDenied("Verified audit authorization is required")
    permitted = set().union(
        *(_ROLE_PERMISSIONS.get(role, frozenset()) for role in principal.roles)
    )
    if operation not in permitted:
        raise AuditAccessDenied(f"Audit operation is not permitted: {operation}")
