"""Authorized orchestration for policy ingestion, review, and activation."""

from __future__ import annotations

import hashlib
from functools import wraps
from pathlib import PurePath
from typing import Callable, TypeVar
from uuid import UUID, uuid5

from app.core.config import settings
from app.observability.tracing import policy_trace, trace_metadata
from app.policies.access import require_policy_access
from app.policies.audit import append_policy_event
from app.policies.chunker import chunk_policy_pages
from app.policies.compiler import compile_policy_candidate
from app.policies.crypto import (
    decrypt_policy_payload,
    encrypt_policy_payload,
    verify_candidate,
)
from app.policies.embeddings import embed_policy_texts
from app.policies.models import (
    ExtractedPolicyPage,
    PolicyActivation,
    PolicyAdminPrincipal,
    PolicyDocumentReceipt,
    PolicyReview,
    PolicyReviewDecision,
    PolicyRuleCandidate,
    PolicyTextChunk,
    StoredPolicyChunk,
    StoredPolicyDocument,
    StoredPolicyPage,
    utc_now,
)
from app.policies.parser import parse_policy_pdf
from app.policies.repository import PolicyRepository, policy_repository


_DOCUMENT_NAMESPACE = UUID("2c9d02d0-d25e-4a68-9a78-837cfcf8ab67")
_PAGE_NAMESPACE = UUID("1286c17a-19aa-42a5-b956-b5b193aee940")


class PolicyLifecycleError(RuntimeError):
    pass


T = TypeVar("T")


def _traced_policy_stage(stage: str) -> Callable:
    def decorate(function: Callable) -> Callable:
        @wraps(function)
        async def wrapped(*args, **kwargs):
            trace_id = kwargs.get("trace_id")
            if not isinstance(trace_id, str) or not trace_id.strip():
                return await function(*args, **kwargs)
            with policy_trace(trace_id, stage) as observation:
                try:
                    result = await function(*args, **kwargs)
                except Exception as exc:
                    observation.update(
                        trace_metadata(
                            "policy",
                            outcome="failed",
                            failure_code="policy_failed",
                            error_type=type(exc).__name__,
                            policy_stage=stage,
                        ),
                        level="ERROR",
                        status_code="policy_failed",
                    )
                    principal = kwargs.get("principal")
                    if isinstance(principal, PolicyAdminPrincipal):
                        try:
                            await append_policy_event(
                                trace_id=trace_id,
                                actor=principal.actor,
                                event_type="policy_operation_failed",
                                action="Policy control-plane operation failed closed",
                                decisions=(
                                    f"stage={stage}",
                                    f"error_type={type(exc).__name__}",
                                ),
                                idempotency_key=f"policy:{stage}:failed:{trace_id}",
                                occurred_at=utc_now(),
                            )
                        except Exception:
                            # The original failure remains authoritative. A
                            # required audit outage already prevents success.
                            pass
                    raise
                observation.update(
                    trace_metadata("policy", outcome="success", policy_stage=stage)
                )
                return result

        return wrapped

    return decorate


class PolicyControlPlane:
    def __init__(self, repository: PolicyRepository = policy_repository) -> None:
        self.repository = repository

    @_traced_policy_stage("upload")
    async def upload_pdf(
        self,
        *,
        principal: PolicyAdminPrincipal,
        trace_id: str,
        file_name: str,
        content: bytes,
        media_type: str = "application/pdf",
    ) -> PolicyDocumentReceipt:
        require_policy_access(principal, "upload")
        if not trace_id.strip():
            raise ValueError("trace_id is required")
        if not file_name or PurePath(file_name).name != file_name:
            raise ValueError("file_name must be a plain file name")
        if media_type != "application/pdf" or not content.startswith(b"%PDF-"):
            raise ValueError("Only PDF policy documents are accepted")
        if len(content) > settings.POLICY_MAX_UPLOAD_BYTES:
            raise ValueError("Policy PDF exceeds the configured upload limit")
        digest = hashlib.sha256(content).hexdigest()
        document_id = uuid5(_DOCUMENT_NAMESPACE, digest)
        now = utc_now()
        document = StoredPolicyDocument(
            document_id=document_id,
            file_name=file_name,
            size_bytes=len(content),
            source_sha256=digest,
            payload=encrypt_policy_payload(content, context=f"document:{document_id}"),
            uploaded_by=principal.actor,
            uploaded_at=now,
        )
        receipt = await self.repository.store_document(document)
        await append_policy_event(
            trace_id=trace_id,
            actor=principal.actor,
            event_type="policy_document_uploaded",
            action="Encrypted policy PDF accepted",
            decisions=(f"source_sha256={digest}", f"duplicate={str(receipt.duplicate).lower()}"),
            idempotency_key=f"policy:upload:{digest}",
            occurred_at=now,
        )
        return receipt

    @_traced_policy_stage("parse")
    async def parse_document(
        self,
        *,
        principal: PolicyAdminPrincipal,
        trace_id: str,
        document_id: UUID,
    ) -> tuple[ExtractedPolicyPage, ...]:
        require_policy_access(principal, "parse")
        document = await self.repository.get_document(document_id)
        content = decrypt_policy_payload(
            document.payload, context=f"document:{document.document_id}"
        )
        pages = parse_policy_pdf(content)
        now = utc_now()
        stored = tuple(
            StoredPolicyPage(
                page_id=uuid5(_PAGE_NAMESPACE, f"{document_id}:{page.page_number}"),
                document_id=document_id,
                page_number=page.page_number,
                payload=encrypt_policy_payload(
                    page.text.encode("utf-8"),
                    context=f"page:{document_id}:{page.page_number}",
                ),
                warnings=page.warnings,
                created_at=now,
            )
            for page in pages
        )
        await self.repository.store_pages(stored)
        await append_policy_event(
            trace_id=trace_id,
            actor=principal.actor,
            event_type="policy_document_parsed",
            action="Policy PDF parsed into encrypted text pages",
            decisions=(f"page_count={len(pages)}",),
            idempotency_key=f"policy:parse:{document_id}",
            occurred_at=now,
        )
        return pages

    @_traced_policy_stage("index")
    async def index_document(
        self,
        *,
        principal: PolicyAdminPrincipal,
        trace_id: str,
        document_id: UUID,
    ) -> tuple[UUID, ...]:
        require_policy_access(principal, "index")
        stored_pages = await self.repository.list_pages(document_id)
        if not stored_pages:
            raise PolicyLifecycleError("Policy document must be parsed before indexing")
        pages = tuple(
            ExtractedPolicyPage(
                page_number=page.page_number,
                text=decrypt_policy_payload(
                    page.payload,
                    context=f"page:{document_id}:{page.page_number}",
                ).decode("utf-8"),
                warnings=page.warnings,
            )
            for page in stored_pages
        )
        chunks = chunk_policy_pages(document_id, pages)
        vectors = await embed_policy_texts(tuple(chunk.text for chunk in chunks))
        now = utc_now()
        stored_chunks = tuple(
            StoredPolicyChunk(
                chunk_id=chunk.chunk_id,
                document_id=document_id,
                page_number=chunk.page_number,
                ordinal=chunk.ordinal,
                section_heading=chunk.section_heading,
                payload=encrypt_policy_payload(
                    chunk.text.encode("utf-8"), context=f"chunk:{chunk.chunk_id}"
                ),
                embedding=vector,
                created_at=now,
            )
            for chunk, vector in zip(chunks, vectors, strict=True)
        )
        await self.repository.store_chunks(stored_chunks)
        await append_policy_event(
            trace_id=trace_id,
            actor=principal.actor,
            event_type="policy_chunks_indexed",
            action="Policy chunks encrypted and vector indexed",
            decisions=(f"chunk_count={len(stored_chunks)}",),
            idempotency_key=f"policy:index:{document_id}",
            occurred_at=now,
        )
        return tuple(chunk.chunk_id for chunk in stored_chunks)

    @_traced_policy_stage("compile")
    async def compile_candidate(
        self,
        *,
        principal: PolicyAdminPrincipal,
        trace_id: str,
        document_ids: tuple[UUID, ...],
    ) -> PolicyRuleCandidate:
        require_policy_access(principal, "compile")
        stored = await self.repository.list_chunks(document_ids)
        if not stored:
            raise PolicyLifecycleError("Indexed policy chunks are required for compilation")
        requested_documents = set(document_ids)
        if len(requested_documents) != len(document_ids):
            raise ValueError("document_ids must be unique")
        if {chunk.document_id for chunk in stored} != requested_documents:
            raise PolicyLifecycleError(
                "Every requested policy document must have indexed chunks"
            )
        chunks = tuple(
            PolicyTextChunk(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                page_number=chunk.page_number,
                ordinal=chunk.ordinal,
                section_heading=chunk.section_heading,
                text=decrypt_policy_payload(
                    chunk.payload, context=f"chunk:{chunk.chunk_id}"
                ).decode("utf-8"),
                plaintext_sha256=chunk.payload.plaintext_sha256,
            )
            for chunk in stored
        )
        candidate = await compile_policy_candidate(
            chunks,
            source_document_ids=tuple(dict.fromkeys(document_ids)),
            actor=principal.actor,
        )
        await self.repository.store_candidate(candidate)
        await append_policy_event(
            trace_id=trace_id,
            actor=principal.actor,
            event_type="policy_candidate_compiled",
            action="Policy rule candidate compiled and sealed",
            decisions=(
                f"candidate_sha256={candidate.candidate_sha256}",
                f"conflict_count={len(candidate.conflicts)}",
            ),
            idempotency_key=f"policy:compile:{candidate.candidate_id}",
            occurred_at=candidate.created_at,
        )
        return candidate

    @_traced_policy_stage("review")
    async def review_candidate(
        self,
        *,
        principal: PolicyAdminPrincipal,
        trace_id: str,
        candidate_id: UUID,
        decision: PolicyReviewDecision,
        reason: str,
    ) -> PolicyReview:
        require_policy_access(principal, "review")
        candidate = await self.repository.get_candidate(candidate_id)
        if not verify_candidate(candidate.model_dump(mode="json")):
            raise PolicyLifecycleError("Policy candidate integrity verification failed")
        if candidate.created_by.actor_id_hmac == principal.actor.actor_id_hmac:
            raise PolicyLifecycleError("Candidate creator cannot approve their own candidate")
        if decision == "approved" and candidate.conflicts:
            raise PolicyLifecycleError("A candidate with unresolved conflicts cannot be approved")
        review = PolicyReview(
            review_id=uuid5(_DOCUMENT_NAMESPACE, f"review:{candidate_id}"),
            candidate_id=candidate_id,
            reviewer=principal.actor,
            decision=decision,
            reason=reason,
            reviewed_at=utc_now(),
        )
        await self.repository.store_review(review)
        await append_policy_event(
            trace_id=trace_id,
            actor=principal.actor,
            event_type="policy_candidate_reviewed",
            action="Policy candidate received an independent human decision",
            decisions=(f"decision={review.decision}",),
            idempotency_key=f"policy:review:{review.review_id}",
            occurred_at=review.reviewed_at,
        )
        return review

    @_traced_policy_stage("activate")
    async def activate_candidate(
        self,
        *,
        principal: PolicyAdminPrincipal,
        trace_id: str,
        candidate_id: UUID,
    ) -> PolicyActivation:
        require_policy_access(principal, "activate")
        candidate = await self.repository.get_candidate(candidate_id)
        review = await self.repository.get_review(candidate_id)
        if not verify_candidate(candidate.model_dump(mode="json")):
            raise PolicyLifecycleError("Policy candidate integrity verification failed")
        if review.decision != "approved" or candidate.conflicts:
            raise PolicyLifecycleError("Only an approved conflict-free candidate may activate")
        if principal.actor.actor_id_hmac in {
            candidate.created_by.actor_id_hmac,
            review.reviewer.actor_id_hmac,
        }:
            raise PolicyLifecycleError("Activation requires an independent policy administrator")

        # Required audit authorization is durably committed before any active
        # policy pointer can change. If this append fails, activation never runs.
        now = utc_now()
        await append_policy_event(
            trace_id=trace_id,
            actor=principal.actor,
            event_type="policy_activation_authorized",
            action="Approved policy candidate authorized for atomic activation",
            decisions=(f"candidate_sha256={candidate.candidate_sha256}",),
            idempotency_key=f"policy:activate:{candidate_id}",
            occurred_at=now,
        )
        return await self.repository.activate(candidate, review, principal.actor)


policy_control_plane = PolicyControlPlane()
