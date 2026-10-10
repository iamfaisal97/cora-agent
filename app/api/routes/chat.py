"""Authenticated contract chat backed by the canonical governed workflow."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Mapping
from uuid import UUID, uuid4

from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from app.api.models import (
    ChatClaimVerdict,
    ChatModelReference,
    ChatVerification,
    ChatCitationReference,
    ChatOutcome,
    ChatRequest,
    ChatResponse,
    ChatStreamStatus,
)
from app.application.models import WorkflowEvent, WorkflowRun, utc_now
from app.application.repository import (
    DocumentUnavailableError,
    DocumentRepository,
    WorkflowRunRepository,
)
from app.auth.dependencies import get_authenticated_user
from app.core.config import settings
from app.evidence.assembler import Citation, EvidencePackage, UploadedDocumentCitation
from app.documents.models import UploadedDocumentContext
from app.graph.state import (
    AuditRecord,
    ConversationTurn,
    CriticVerdict,
    GovernanceMetadata,
    HumanReviewRequest,
    UserContext,
    WriterMetadata,
)
from app.graph.workflow import invoke_workflow
from app.observability.tracing import async_private_trace_url


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["chat"])


class ApplicationIdentityRequired(ValueError):
    pass


def _application_user_id(user_context: UserContext) -> UUID:
    try:
        return UUID(user_context.user_id)
    except (TypeError, ValueError) as exc:
        raise ApplicationIdentityRequired(
            "An application account is required for persisted chat workflows"
        ) from exc


def _governance(result: Mapping[str, object]) -> GovernanceMetadata | None:
    # Absent when the workflow stopped before Governance ran (Planner failure).
    raw = result.get("governance_metadata")
    return None if raw is None else GovernanceMetadata.model_validate(raw)


def _outcome(result: Mapping[str, object]) -> ChatOutcome:
    governance = _governance(result)
    if governance is None:
        return "blocked"
    if not governance.is_compliant:
        return "governance_denied"
    if result.get("human_review_request") is not None:
        HumanReviewRequest.model_validate(result["human_review_request"])
        return "human_review"
    writer = WriterMetadata.model_validate(result.get("writer_metadata"))
    if writer.status == "insufficient_evidence":
        return "insufficient_evidence"
    if writer.status != "generated":
        return "blocked"
    verdict = CriticVerdict.model_validate(result.get("critic_verdict"))
    if verdict.decision != "approve":
        return "blocked"
    return "completed"


def _citation_references(
    result: Mapping[str, object],
) -> tuple[ChatCitationReference, ...]:
    packages = result.get("evidence_packages", [])
    if not isinstance(packages, list):
        raise ValueError("workflow evidence package collection is malformed")
    writer_metadata = WriterMetadata.model_validate(result.get("writer_metadata"))
    used_citations = set(writer_metadata.citations_used)
    references: dict[str, ChatCitationReference] = {}
    for raw_package in packages:
        package = EvidencePackage.model_validate(raw_package)
        for citation in package.citations:
            if citation.citation_id not in used_citations:
                continue
            is_contract = isinstance(citation, Citation)
            references[citation.citation_id] = ChatCitationReference(
                citation_id=citation.citation_id,
                source_kind=citation.source_kind,
                document_id=citation.document_id,
                document_name=citation.document_name,
                clause_type=citation.clause_type if is_contract else None,
                page_number=(
                    citation.page_number
                    if isinstance(citation, UploadedDocumentCitation)
                    else None
                ),
                chunk_ordinal=(
                    citation.chunk_ordinal
                    if isinstance(citation, UploadedDocumentCitation)
                    else None
                ),
            )
    return tuple(references.values())


def _verification(
    result: Mapping[str, object],
    audit: tuple[AuditRecord, ...],
    *,
    publication_approved: bool,
) -> ChatVerification | None:
    raw = result.get("critic_verdict")
    if raw is None:
        return None
    verdict = CriticVerdict.model_validate(raw)
    critic_records = [record for record in audit if record.node_name == "critic"]
    source = "deterministic"
    for decision in (critic_records[-1].policy_decisions if critic_records else ()):
        if decision.startswith("verification_source="):
            source = decision.split("=", 1)[1]
    writer = result.get("writer_metadata")
    claims = tuple(
        WriterMetadata.model_validate(writer).claims
    ) if writer is not None else ()
    documents: set[str] = set()
    for package in result.get("evidence_packages", []) or []:
        citations = (
            package.get("citations", ()) if isinstance(package, dict) else getattr(package, "citations", ())
        )
        for citation in citations:
            document_id = (
                citation.get("document_id") if isinstance(citation, dict) else getattr(citation, "document_id", None)
            )
            if document_id:
                documents.add(str(document_id))
    by_index = {v.claim_index: v for v in verdict.claim_verdicts}
    return ChatVerification(
        decision=verdict.decision,
        verification_source=source if source in ("deterministic", "claim_verifier", "llm_gateway") else "deterministic",
        grounding_ok=verdict.grounding_ok,
        citations_ok=verdict.citations_ok,
        policy_ok=verdict.policy_ok,
        leakage_ok=verdict.leakage_ok,
        risk_level=result.get("risk_level") if result.get("risk_level") in ("Low", "Medium", "High", "Critical") else None,
        revision_count=int(result.get("revision_count") or 0),
        evidence_document_count=len(documents),
        claims=tuple(
            ChatClaimVerdict(
                index=index,
                text=claim.text,
                support=by_index[index].support,
                reason=by_index[index].reason,
            )
            for index, claim in enumerate(claims)
            if index in by_index
        )
        if publication_approved
        else (),
    )


def _model_reference(model_id: object) -> ChatModelReference:
    selected = model_id if isinstance(model_id, str) and settings.is_selectable_model(model_id) else None
    resolved = selected or settings.LLM_MODEL
    return ChatModelReference(
        id=resolved,
        label=settings.model_label(resolved),
        default=resolved == settings.LLM_MODEL,
    )


def _require_selectable_model(request: ChatRequest) -> None:
    if not settings.is_selectable_model(request.model_id):
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail="Unknown model selection.",
        )


def _chat_response(result: Mapping[str, object], trace_id: str) -> ChatResponse:
    final_response = result.get("final_response")
    if not isinstance(final_response, str) or not final_response.strip():
        raise ValueError("workflow did not produce a publication-safe final response")

    governance = _governance(result)
    raw_audit = result.get("audit_trace", [])
    raw_records = result.get("retrieved_clauses", [])
    raw_upload_records = result.get("retrieved_upload_chunks", [])
    if (
        not isinstance(raw_audit, list)
        or not isinstance(raw_records, list)
        or not isinstance(raw_upload_records, list)
    ):
        raise ValueError("workflow transparency collections are malformed")
    audit = tuple(AuditRecord.model_validate(record) for record in raw_audit)
    tools = tuple(
        dict.fromkeys(tool for record in audit for tool in record.tools_invoked)
    )
    outcome = _outcome(result)
    publication_approved = outcome == "completed"

    return ChatResponse(
        message=final_response.strip(),
        trace_id=trace_id,
        mode="governed",
        outcome=outcome,
        policy_compliant=governance.is_compliant if governance else None,
        policy_source=governance.policy_source if governance else None,
        retrieval_tools=tools,
        retrieved_record_count=(
            len(raw_records) + len(raw_upload_records)
            if publication_approved
            else 0
        ),
        audit_event_count=len(audit),
        citations=_citation_references(result) if publication_approved else (),
        trace_url=None,
        verification=_verification(result, audit, publication_approved=publication_approved),
        model=_model_reference(result.get("model_id")),
    )


EventCallback = Callable[[WorkflowEvent], Awaitable[None]]


class ChatExecutionService:
    """Run canonical workflows with safe application-event persistence."""

    def __init__(
        self,
        *,
        run_repository: WorkflowRunRepository | None = None,
        document_repository: DocumentRepository | None = None,
        persist_runs: bool = True,
    ) -> None:
        self.run_repository = run_repository or WorkflowRunRepository()
        self.document_repository = document_repository or DocumentRepository()
        self.persist_runs = persist_runs

    async def execute(
        self,
        request: ChatRequest,
        user_context: UserContext,
        *,
        on_event: EventCallback | None = None,
    ) -> ChatResponse:
        trace_uuid = uuid4()
        trace_id = str(trace_uuid)
        owner_user_id = (
            _application_user_id(user_context) if self.persist_runs else UUID(int=0)
        )
        run_created = False
        claimed_document = None

        async def emit(
            event_type: str,
            node_name: str | None,
            event_status: str,
            safe_details: dict[str, object],
        ) -> None:
            if not self.persist_runs:
                return
            event = await self.run_repository.append_next_event(
                trace_id=trace_uuid,
                event_id=uuid4(),
                event_type=event_type,
                node_name=node_name,
                status=event_status,
                occurred_at=utc_now(),
                safe_details=safe_details,
            )
            if on_event is not None:
                await on_event(event)

        try:
            if self.persist_runs:
                await self.run_repository.create_run(
                    WorkflowRun(
                        trace_id=trace_uuid,
                        owner_user_id=owner_user_id,
                        thread_id=request.thread_id,
                        started_at=utc_now(),
                    )
                )
                run_created = True
                await emit("run_started", None, "started", {})

            upload_context = None
            if request.document_id is not None:
                if not self.persist_runs:
                    raise RuntimeError("Document workflows require application persistence")
                claimed_document = await self.document_repository.claim_ready_document(
                    document_id=request.document_id,
                    owner_user_id=owner_user_id,
                    thread_id=request.thread_id,
                    trace_id=trace_uuid,
                    claimed_at=utc_now(),
                )
                upload_context = UploadedDocumentContext(
                    document_id=claimed_document.document_id,
                    owner_user_id=claimed_document.owner_user_id,
                    thread_id=claimed_document.thread_id,
                    trace_id=trace_uuid,
                    sanitized_filename=claimed_document.sanitized_filename,
                    content_sha256=claimed_document.content_sha256,
                )

            initial_state = {
                "trace_id": trace_id,
                "user_query": request.message,
                "user_context": user_context,
                "uploaded_document": upload_context,
                "retrieved_upload_chunks": [],
                "revision_count": 0,
                "evidence_packages": [],
                "audit_trace": [],
                "conversation_history": [
                    ConversationTurn(
                        role=turn.role,
                        content=turn.content,
                        citation_ids=turn.citation_ids,
                    )
                    for turn in request.history
                ],
                "focus_document_ids": [],
                "model_id": request.model_id,
            }
            result = (
                await invoke_workflow(initial_state, event_sink=emit)
                if self.persist_runs
                else await invoke_workflow(initial_state)
            )
            response = _chat_response(result, trace_id)
            response = response.model_copy(
                update={"trace_url": await async_private_trace_url(trace_id)}
            )
            if self.persist_runs:
                terminal_status = (
                    "succeeded" if response.outcome == "completed" else "blocked"
                )
                await emit(
                    "run_completed",
                    None,
                    terminal_status,
                    {"outcome": response.outcome},
                )
                await self.run_repository.complete_run(
                    trace_id=trace_uuid,
                    owner_user_id=owner_user_id,
                    status="completed",
                    outcome=response.outcome,
                    completed_at=utc_now(),
                )
            return response
        except asyncio.CancelledError:
            if run_created:
                try:
                    await emit(
                        "run_failed", None, "failed", {"outcome": "interrupted"}
                    )
                    await self.run_repository.complete_run(
                        trace_id=trace_uuid,
                        owner_user_id=owner_user_id,
                        status="interrupted",
                        outcome="interrupted",
                        completed_at=utc_now(),
                    )
                except Exception:
                    logger.exception("Failed to persist interrupted run state")
            raise
        except Exception:
            if run_created:
                try:
                    await emit("run_failed", None, "failed", {"outcome": "failed"})
                    await self.run_repository.complete_run(
                        trace_id=trace_uuid,
                        owner_user_id=owner_user_id,
                        status="failed",
                        outcome="failed",
                        completed_at=utc_now(),
                    )
                except Exception:
                    logger.exception("Failed to persist terminal application run state")
            raise
        finally:
            if claimed_document is not None:
                try:
                    released = await self.document_repository.release_document_claim(
                        document_id=claimed_document.document_id,
                        owner_user_id=owner_user_id,
                        thread_id=request.thread_id,
                        trace_id=trace_uuid,
                    )
                    if not released:
                        logger.error("Trace-bound uploaded-document claim was not released")
                except Exception:
                    logger.exception("Failed to release uploaded-document claim")


async def get_chat_execution_service() -> ChatExecutionService:
    return ChatExecutionService()


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    user_context: UserContext = Depends(get_authenticated_user),
    service: ChatExecutionService = Depends(get_chat_execution_service),
) -> ChatResponse:
    """Invoke the requested authenticated CORA chat capability."""
    _require_selectable_model(request)
    try:
        return await service.execute(request, user_context)
    except asyncio.CancelledError:
        raise
    except ApplicationIdentityRequired as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="An active application account is required.",
        ) from exc
    except DocumentUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_410_GONE,
            detail="The uploaded document is unavailable or has expired.",
        ) from exc
    except (ValidationError, ValueError, RuntimeError, OSError) as exc:
        logger.exception("CORA workflow failed closed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CORA could not produce a response.",
        ) from exc
    except Exception as exc:
        logger.exception("Unexpected CORA workflow failure")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CORA could not produce a response.",
        ) from exc


def _sse(event: str, payload: Mapping[str, object]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(payload, default=str)}\n\n".encode()


@router.post("/chat/stream")
async def chat_stream(
    request: ChatRequest,
    user_context: UserContext = Depends(get_authenticated_user),
    service: ChatExecutionService = Depends(get_chat_execution_service),
) -> StreamingResponse:
    _require_selectable_model(request)
    try:
        _application_user_id(user_context)
    except ApplicationIdentityRequired as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="An active application account is required.",
        ) from exc

    async def generate():
        queue: asyncio.Queue[WorkflowEvent] = asyncio.Queue()

        async def receive_event(event: WorkflowEvent) -> None:
            await queue.put(event)

        task = asyncio.create_task(
            service.execute(request, user_context, on_event=receive_event)
        )
        try:
            while not task.done() or not queue.empty():
                try:
                    event = await asyncio.wait_for(queue.get(), timeout=0.1)
                except TimeoutError:
                    continue
                payload = ChatStreamStatus(
                    trace_id=event.trace_id,
                    sequence_number=event.sequence_number,
                    event_type=event.event_type,
                    node_name=event.node_name,
                    status=event.status,
                    occurred_at=event.occurred_at,
                    safe_details=dict(event.safe_details),
                )
                yield _sse("status", payload.model_dump(mode="json"))
            response = await task
            yield _sse("final", response.model_dump(mode="json"))
        except asyncio.CancelledError:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            raise
        except DocumentUnavailableError:
            logger.info("Streaming document context is unavailable")
            yield _sse(
                "error",
                {
                    "schema_version": "cora.chat-stream.v1",
                    "code": "document_unavailable",
                },
            )
        except Exception:
            logger.exception("Streaming CORA workflow failed closed")
            yield _sse(
                "error",
                {
                    "schema_version": "cora.chat-stream.v1",
                    "code": "response_unavailable",
                },
            )

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )
