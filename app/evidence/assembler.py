"""Deterministic conversion of governed retrieval rows into Writer-safe evidence."""

from __future__ import annotations

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from app.retrieval.models import ContractClauseRecord


class Citation(BaseModel):
    """An immutable, traceable reference to one retrieved contract clause."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    citation_id: str = Field(
        description="Deterministic citation token the Writer must use in claims."
    )
    clause_id: int = Field(description="Immutable contract_clauses primary key.")
    document_id: str = Field(description="Stable source-document identifier.")
    document_name: str | None = Field(
        default=None,
        description="Human-readable document name when supplied by ingestion.",
    )
    clause_type: str = Field(description="Dataset clause category.")
    clause_text: str = Field(description="Exact governed clause text.")


class EvidencePackage(BaseModel):
    """The complete Writer-safe evidence boundary for one retrieval request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    citations: tuple[Citation, ...] = Field(default_factory=tuple)
    formatted_context: str = Field(
        default="",
        description="LLM-ready evidence text containing only approved citation data.",
    )


class EvidenceAssembler:
    """Build deterministic citation packages without interpretation or LLM usage."""

    @staticmethod
    def _citation_id(record: ContractClauseRecord) -> str:
        return f"[doc_{record.document_id}_clause_{record.id}]"

    @classmethod
    def _citation_from_record(cls, record: ContractClauseRecord) -> Citation:
        return Citation(
            citation_id=cls._citation_id(record),
            clause_id=record.id,
            document_id=record.document_id,
            document_name=record.document_name,
            clause_type=record.clause_type,
            clause_text=record.clause_text,
        )

    @staticmethod
    def _format_citation(citation: Citation) -> str:
        document_name = citation.document_name or "Unknown document"
        return (
            f"{citation.citation_id}\n"
            f"Clause Type: {citation.clause_type}\n"
            f"Document: {document_name}\n"
            "Clause Text:\n"
            f"{citation.clause_text}"
        )

    def assemble(self, records: list[ContractClauseRecord]) -> EvidencePackage:
        """Convert governed retrieval results into deduplicated Writer evidence.

        Records are deduplicated by immutable database primary key while
        preserving retrieval order. Conflicting data for one primary key is a
        data-integrity failure and is never silently merged.
        """
        citations_by_clause_id: dict[int, Citation] = {}

        for record in records:
            citation = self._citation_from_record(record)
            existing = citations_by_clause_id.get(record.id)

            if existing is None:
                citations_by_clause_id[record.id] = citation
            elif existing != citation:
                raise ValueError(
                    "Conflicting retrieval records share clause ID "
                    f"{record.id}; evidence assembly stopped."
                )

        citations = tuple(citations_by_clause_id.values())
        formatted_context = "\n\n".join(
            self._format_citation(citation) for citation in citations
        )
        return EvidencePackage(
            citations=citations,
            formatted_context=formatted_context,
        )
