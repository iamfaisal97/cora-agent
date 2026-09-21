"""Parameterized PostgreSQL persistence for immutable policy records."""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID, uuid4, uuid5

from pgvector import Vector

from app.observability.audit.models import AuditActorReference
from app.policies.database import PolicyDatabasePool, policy_runtime_pool, policy_writer_pool
from app.policies.models import (
    ActivePolicySnapshot,
    EncryptedPolicyPayload,
    PolicyActivation,
    PolicyApproval,
    PolicyDocumentReceipt,
    PolicyReview,
    PolicyRuleCandidate,
    StoredPolicyChunk,
    StoredPolicyDocument,
    StoredPolicyPage,
    utc_now,
)
from app.policies.crypto import decrypt_policy_payload, encrypt_policy_payload


class PolicyRepositoryError(RuntimeError):
    pass


_LIFECYCLE_NAMESPACE = UUID("0d50e452-0dd0-4d0f-bd5e-e57bfa20f9e1")


async def _record_lifecycle(
    connection,
    *,
    stage: str,
    idempotency_key: str,
    occurred_at,
    document_id: UUID | None = None,
    candidate_id: UUID | None = None,
    payload: dict[str, object] | None = None,
) -> None:
    await connection.execute(
        """
        INSERT INTO cora_policy.policy_lifecycle_events (
            event_id, document_id, candidate_id, stage,
            idempotency_key, event_payload, occurred_at
        ) VALUES ($1,$2,$3,$4,$5,$6,$7)
        ON CONFLICT (idempotency_key) DO NOTHING
        """,
        uuid5(_LIFECYCLE_NAMESPACE, idempotency_key),
        document_id,
        candidate_id,
        stage,
        idempotency_key,
        payload or {"stage": stage},
        occurred_at,
    )


def _payload(row: object) -> EncryptedPolicyPayload:
    return EncryptedPolicyPayload(
        encryption_key_id=row["encryption_key_id"],
        nonce=bytes(row["nonce"]),
        ciphertext=bytes(row["ciphertext"]),
        plaintext_sha256=row["plaintext_sha256"],
    )


class PolicyRepository:
    def __init__(
        self,
        *,
        writer_pool: PolicyDatabasePool = policy_writer_pool,
        runtime_pool: PolicyDatabasePool = policy_runtime_pool,
    ) -> None:
        self.writer_pool = writer_pool
        self.runtime_pool = runtime_pool

    async def store_document(self, document: StoredPolicyDocument) -> PolicyDocumentReceipt:
        async with self.writer_pool.connection() as connection:
            async with connection.transaction():
                inserted = await connection.fetchval(
                    """
                    INSERT INTO cora_policy.policy_documents (
                        document_id, file_name, media_type, size_bytes, source_sha256,
                        encryption_key_id, nonce, ciphertext, uploaded_by_type,
                        uploaded_by_hmac, uploaded_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)
                    ON CONFLICT (source_sha256) DO NOTHING
                    RETURNING document_id
                    """,
                    document.document_id,
                    document.file_name,
                    document.media_type,
                    document.size_bytes,
                    document.source_sha256,
                    document.payload.encryption_key_id,
                    document.payload.nonce,
                    document.payload.ciphertext,
                    document.uploaded_by.actor_type,
                    document.uploaded_by.actor_id_hmac,
                    document.uploaded_at,
                )
                row = await connection.fetchrow(
                    "SELECT document_id, source_sha256, uploaded_at FROM cora_policy.policy_documents WHERE source_sha256=$1",
                    document.source_sha256,
                )
                await _record_lifecycle(
                    connection,
                    stage="uploaded",
                    document_id=document.document_id,
                    idempotency_key=f"document:{document.source_sha256}:uploaded",
                    occurred_at=document.uploaded_at,
                    payload={"stage": "uploaded", "source_sha256": document.source_sha256},
                )
        if row is None:
            raise PolicyRepositoryError("Policy document was not persisted")
        return PolicyDocumentReceipt(
            document_id=row["document_id"],
            source_sha256=row["source_sha256"],
            uploaded_at=row["uploaded_at"],
            duplicate=inserted is None,
        )

    async def get_document(self, document_id: UUID) -> StoredPolicyDocument:
        async with self.writer_pool.connection() as connection:
            row = await connection.fetchrow(
                "SELECT * FROM cora_policy.policy_documents WHERE document_id=$1", document_id
            )
        if row is None:
            raise PolicyRepositoryError("Policy document was not found")
        from app.observability.audit.models import AuditActorReference

        return StoredPolicyDocument(
            document_id=row["document_id"], file_name=row["file_name"],
            media_type=row["media_type"], size_bytes=row["size_bytes"],
            source_sha256=row["source_sha256"], payload=_payload(row),
            uploaded_by=AuditActorReference(
                actor_type=row["uploaded_by_type"],
                actor_id_hmac=row["uploaded_by_hmac"],
            ),
            uploaded_at=row["uploaded_at"],
        )

    async def store_pages(self, pages: Sequence[StoredPolicyPage]) -> None:
        if not pages:
            raise ValueError("At least one policy page is required")
        if len({page.document_id for page in pages}) != 1:
            raise ValueError("Policy pages must belong to one document")
        async with self.writer_pool.connection() as connection:
            async with connection.transaction():
                await connection.executemany(
                    """
                    INSERT INTO cora_policy.policy_pages (
                        page_id, document_id, page_number, plaintext_sha256,
                        encryption_key_id, nonce, ciphertext, warnings, created_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9)
                    ON CONFLICT (document_id, page_number) DO NOTHING
                    """,
                    [(
                        page.page_id, page.document_id, page.page_number,
                        page.payload.plaintext_sha256, page.payload.encryption_key_id,
                        page.payload.nonce, page.payload.ciphertext, list(page.warnings), page.created_at,
                    ) for page in pages],
                )
                await _record_lifecycle(
                    connection,
                    stage="parsed",
                    document_id=pages[0].document_id,
                    idempotency_key=f"document:{pages[0].document_id}:parsed",
                    occurred_at=pages[0].created_at,
                    payload={"stage": "parsed", "page_count": len(pages)},
                )

    async def list_pages(self, document_id: UUID) -> tuple[StoredPolicyPage, ...]:
        async with self.writer_pool.connection() as connection:
            rows = await connection.fetch(
                "SELECT * FROM cora_policy.policy_pages WHERE document_id=$1 ORDER BY page_number", document_id
            )
        return tuple(
            StoredPolicyPage(
                page_id=row["page_id"], document_id=row["document_id"], page_number=row["page_number"],
                payload=_payload(row), warnings=tuple(row["warnings"]), created_at=row["created_at"],
            ) for row in rows
        )

    async def store_chunks(self, chunks: Sequence[StoredPolicyChunk]) -> None:
        if not chunks:
            raise ValueError("At least one policy chunk is required")
        if len({chunk.document_id for chunk in chunks}) != 1:
            raise ValueError("Policy chunks must belong to one document")
        async with self.writer_pool.connection() as connection:
            async with connection.transaction():
                await connection.executemany(
                    """
                    INSERT INTO cora_policy.policy_chunks (
                        chunk_id, document_id, page_number, ordinal, section_heading,
                        plaintext_sha256, encryption_key_id, nonce, ciphertext, embedding, created_at
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11)
                    ON CONFLICT (chunk_id) DO NOTHING
                    """,
                    [(
                        chunk.chunk_id, chunk.document_id, chunk.page_number, chunk.ordinal,
                        None, chunk.payload.plaintext_sha256,
                        chunk.payload.encryption_key_id, chunk.payload.nonce, chunk.payload.ciphertext,
                        Vector(chunk.embedding), chunk.created_at,
                    ) for chunk in chunks],
                )
                await _record_lifecycle(
                    connection,
                    stage="indexed",
                    document_id=chunks[0].document_id,
                    idempotency_key=f"document:{chunks[0].document_id}:indexed",
                    occurred_at=chunks[0].created_at,
                    payload={"stage": "indexed", "chunk_count": len(chunks)},
                )

    async def list_chunks(self, document_ids: Sequence[UUID]) -> tuple[StoredPolicyChunk, ...]:
        async with self.writer_pool.connection() as connection:
            rows = await connection.fetch(
                "SELECT * FROM cora_policy.policy_chunks WHERE document_id = ANY($1::uuid[]) ORDER BY document_id,page_number,ordinal",
                list(document_ids),
            )
        return tuple(
            StoredPolicyChunk(
                chunk_id=row["chunk_id"], document_id=row["document_id"], page_number=row["page_number"],
                ordinal=row["ordinal"], section_heading=row["section_heading"], payload=_payload(row),
                embedding=tuple(float(value) for value in row["embedding"]), created_at=row["created_at"],
            ) for row in rows
        )

    async def store_candidate(self, candidate: PolicyRuleCandidate) -> None:
        async with self.writer_pool.connection() as connection:
            async with connection.transaction():
                await connection.execute(
                    """
                    INSERT INTO cora_policy.policy_rule_candidates (
                        candidate_id, source_document_ids, created_by_hmac, created_at,
                        model_name, prompt_version, candidate_sha256, key_id, candidate_mac, candidate_payload
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)
                    ON CONFLICT (candidate_id) DO NOTHING
                    """,
                    candidate.candidate_id, list(candidate.source_document_ids), candidate.created_by.actor_id_hmac,
                    candidate.created_at, candidate.model_name, candidate.prompt_version,
                    candidate.candidate_sha256, candidate.key_id, candidate.candidate_mac,
                    candidate.model_dump(mode="json"),
                )
                await _record_lifecycle(
                    connection,
                    stage="compiled",
                    candidate_id=candidate.candidate_id,
                    idempotency_key=f"candidate:{candidate.candidate_id}:compiled",
                    occurred_at=candidate.created_at,
                    payload={
                        "stage": "compiled",
                        "candidate_sha256": candidate.candidate_sha256,
                        "conflict_count": len(candidate.conflicts),
                    },
                )

    async def get_candidate(self, candidate_id: UUID, *, runtime: bool = False) -> PolicyRuleCandidate:
        pool = self.runtime_pool if runtime else self.writer_pool
        async with pool.connection() as connection:
            payload = await connection.fetchval(
                "SELECT candidate_payload FROM cora_policy.policy_rule_candidates WHERE candidate_id=$1", candidate_id
            )
        if payload is None:
            raise PolicyRepositoryError("Policy candidate was not found")
        return PolicyRuleCandidate.model_validate(payload)

    async def store_review(self, review: PolicyReview) -> None:
        reason_payload = encrypt_policy_payload(
            review.reason.encode("utf-8"), context=f"review:{review.review_id}"
        )
        async with self.writer_pool.connection() as connection:
            async with connection.transaction():
                result = await connection.execute(
                """
                INSERT INTO cora_policy.policy_reviews (
                    review_id,candidate_id,reviewer_hmac,decision,reason_sha256,
                    reason_encryption_key_id,reason_nonce,reason_ciphertext,
                    reviewed_at,approval_payload
                ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10)
                ON CONFLICT (candidate_id) DO NOTHING
                """,
                    review.review_id, review.candidate_id, review.reviewer.actor_id_hmac,
                    review.decision, reason_payload.plaintext_sha256,
                    reason_payload.encryption_key_id, reason_payload.nonce,
                    reason_payload.ciphertext, review.reviewed_at,
                    review.approval.model_dump(mode="json"),
                )
                if result == "INSERT 0 0":
                    raise PolicyRepositoryError("Policy candidate already has a review")
                await _record_lifecycle(
                    connection,
                    stage="reviewed",
                    candidate_id=review.candidate_id,
                    idempotency_key=f"candidate:{review.candidate_id}:reviewed",
                    occurred_at=review.reviewed_at,
                    payload={"stage": "reviewed", "decision": review.decision},
                )
    async def get_review(self, candidate_id: UUID) -> PolicyReview:
        async with self.writer_pool.connection() as connection:
            row = await connection.fetchrow(
                "SELECT * FROM cora_policy.policy_reviews WHERE candidate_id=$1", candidate_id
            )
        if row is None:
            raise PolicyRepositoryError("Policy candidate has not been reviewed")
        approval = PolicyApproval.model_validate(row["approval_payload"])
        reason_payload = EncryptedPolicyPayload(
            encryption_key_id=row["reason_encryption_key_id"],
            nonce=bytes(row["reason_nonce"]),
            ciphertext=bytes(row["reason_ciphertext"]),
            plaintext_sha256=row["reason_sha256"],
        )
        return PolicyReview(
            **approval.model_dump(),
            reason=decrypt_policy_payload(
                reason_payload, context=f"review:{approval.review_id}"
            ).decode("utf-8"),
        )

    async def activate(
        self,
        candidate: PolicyRuleCandidate,
        review: PolicyReview,
        actor: AuditActorReference,
    ) -> PolicyActivation:
        if review.candidate_id != candidate.candidate_id or review.decision != "approved":
            raise PolicyRepositoryError("Activation requires the candidate's approved review")
        if candidate.conflicts:
            raise PolicyRepositoryError("A conflicting policy candidate cannot activate")
        activation_id = uuid4()
        activated_at = utc_now()
        async with self.writer_pool.connection() as connection:
            async with connection.transaction(isolation="serializable"):
                await connection.execute("SELECT pg_advisory_xact_lock(hashtext('cora-policy-activation'))")
                previous = await connection.fetchrow(
                    "SELECT activation_id,sequence_number FROM cora_policy.policy_activations ORDER BY sequence_number DESC LIMIT 1"
                )
                persisted_candidate = await connection.fetchval(
                    "SELECT candidate_payload FROM cora_policy.policy_rule_candidates WHERE candidate_id=$1",
                    candidate.candidate_id,
                )
                persisted_review = await connection.fetchval(
                    "SELECT approval_payload FROM cora_policy.policy_reviews WHERE candidate_id=$1",
                    candidate.candidate_id,
                )
                if persisted_candidate != candidate.model_dump(mode="json"):
                    raise PolicyRepositoryError(
                        "Persisted policy candidate does not match activation input"
                    )
                if persisted_review != review.approval.model_dump(mode="json"):
                    raise PolicyRepositoryError(
                        "Persisted policy review does not match activation input"
                    )
                sequence = 1 if previous is None else previous["sequence_number"] + 1
                activation = PolicyActivation(
                    activation_id=activation_id, sequence_number=sequence,
                    candidate_id=candidate.candidate_id,
                    previous_activation_id=(previous["activation_id"] if previous else None),
                    activated_by=actor, activated_at=activated_at,
                )
                await connection.execute(
                    """
                    INSERT INTO cora_policy.policy_activations (
                        activation_id,sequence_number,candidate_id,previous_activation_id,
                        activated_by_hmac,activated_at,activation_payload
                    ) VALUES ($1,$2,$3,$4,$5,$6,$7)
                    """,
                    activation.activation_id, activation.sequence_number, activation.candidate_id,
                    activation.previous_activation_id, actor.actor_id_hmac, activation.activated_at,
                    activation.model_dump(mode="json"),
                )
                await _record_lifecycle(
                    connection,
                    stage="activated",
                    candidate_id=candidate.candidate_id,
                    idempotency_key=f"candidate:{candidate.candidate_id}:activated",
                    occurred_at=activation.activated_at,
                    payload={
                        "stage": "activated",
                        "activation_id": str(activation.activation_id),
                        "sequence_number": activation.sequence_number,
                    },
                )
        return activation

    async def get_active_snapshot(self) -> ActivePolicySnapshot:
        async with self.runtime_pool.connection() as connection:
            row = await connection.fetchrow(
                """
                SELECT a.activation_payload, c.candidate_payload, r.approval_payload
                FROM cora_policy.policy_activations a
                JOIN cora_policy.policy_rule_candidates c ON c.candidate_id=a.candidate_id
                JOIN cora_policy.policy_reviews r ON r.candidate_id=c.candidate_id
                ORDER BY a.sequence_number DESC LIMIT 1
                """
            )
        if row is None:
            raise PolicyRepositoryError("No active policy version exists")
        return ActivePolicySnapshot(
            activation=PolicyActivation.model_validate(row["activation_payload"]),
            candidate=PolicyRuleCandidate.model_validate(row["candidate_payload"]),
            review=PolicyApproval.model_validate(row["approval_payload"]),
        )


policy_repository = PolicyRepository()
