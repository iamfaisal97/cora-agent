import pytest

from app.observability.audit.access import AuditAccessDenied, require_audit_access
from app.observability.audit.models import AuditActorReference, AuditPrincipal


def _principal(role: str, *, authorized: bool = True) -> AuditPrincipal:
    return AuditPrincipal(
        actor=AuditActorReference(actor_type="reviewer", actor_id_hmac="a" * 64),
        roles=(role,),
        is_authorized=authorized,
    )


@pytest.mark.parametrize(
    ("role", "operation"),
    [
        ("audit_reader", "read_events"),
        ("audit_exporter", "export_bundle"),
        ("audit_reviewer", "assign_review"),
        ("audit_reviewer", "decide_review"),
        ("audit_reviewer", "resume_workflow"),
        ("audit_admin", "read_artifacts"),
        ("audit_admin", "verify_recovery"),
    ],
)
def test_audit_role_permissions_are_explicit(role, operation):
    require_audit_access(_principal(role), operation)


def test_unknown_role_and_unauthorized_principal_fail_closed():
    with pytest.raises(AuditAccessDenied):
        require_audit_access(_principal("unknown"), "read_events")
    with pytest.raises(AuditAccessDenied):
        require_audit_access(
            _principal("audit_admin", authorized=False),
            "read_events",
        )
