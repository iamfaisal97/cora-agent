"""Deterministic conversion of governed retrieval rows into Writer-safe evidence."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator

if TYPE_CHECKING:
    from app.documents.models import UploadedDocumentChunkRecord
    from app.retrieval.models import ContractClauseRecord


_PARTIES_MAX_CHARS = 400


def _document_parties(metadata: object) -> str | None:
    parties = metadata.get("parties") if isinstance(metadata, dict) else None
    if not isinstance(parties, str) or not parties.strip():
        return None
    parties = " ".join(parties.split())
    if len(parties) > _PARTIES_MAX_CHARS:
        parties = parties[: _PARTIES_MAX_CHARS - 1].rstrip() + "…"
    return parties


class Citation(BaseModel):
    """An immutable, traceable reference to one retrieved contract clause."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_kind: Literal["institutional_contract"] = "institutional_contract"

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
    document_parties: str | None = Field(
        default=None,
        max_length=_PARTIES_MAX_CHARS,
        description=(
            "Parties of the source contract, so a clause that does not name "
            "them can still be attributed to the right agreement."
        ),
    )


class UploadedDocumentCitation(BaseModel):
    """An immutable citation to one owner-bound uploaded-document chunk."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_kind: Literal["user_upload"] = "user_upload"
    citation_id: str
    chunk_id: str
    document_id: str
    document_name: str
    page_number: int = Field(ge=1)
    chunk_ordinal: int = Field(ge=0)
    section_heading: str | None = None
    chunk_text: str = Field(min_length=1)


EvidenceCitation = Annotated[
    Union[Citation, UploadedDocumentCitation],
    Field(discriminator="source_kind"),
]


class EvidencePackage(BaseModel):
    """The complete Writer-safe evidence boundary for one retrieval request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    citations: tuple[EvidenceCitation, ...] = Field(default_factory=tuple)
    formatted_context: str = Field(
        default="",
        description="LLM-ready evidence text containing only approved citation data.",
    )

    @field_validator("citations", mode="before")
    @classmethod
    def _default_legacy_contract_kind(cls, value):
        if not isinstance(value, (list, tuple)):
            return value
        normalized = []
        for item in value:
            if isinstance(item, dict) and "source_kind" not in item:
                item = {"source_kind": "institutional_contract", **item}
            normalized.append(item)
        return tuple(normalized)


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
            document_parties=_document_parties(record.metadata),
        )

    @staticmethod
    def _format_citation(citation: Citation) -> str:
        document_name = citation.document_name or "Unknown document"
        return (
            f"{citation.citation_id}\n"
            "Source Type: Institutional contract database\n"
            f"Clause Type: {citation.clause_type}\n"
            f"Document: {document_name}\n"
            + (
                f"Document Parties: {citation.document_parties}\n"
                if citation.document_parties
                else ""
            )
            + "Clause Text:\n"
            f"{citation.clause_text}"
        )

    @staticmethod
    def _upload_citation_id(record: UploadedDocumentChunkRecord) -> str:
        return (
            f"[upload_{record.document_id}_page_{record.page_number}_"
            f"chunk_{record.chunk_ordinal}]"
        )

    @classmethod
    def _upload_citation(
        cls, record: UploadedDocumentChunkRecord
    ) -> UploadedDocumentCitation:
        return UploadedDocumentCitation(
            citation_id=cls._upload_citation_id(record),
            chunk_id=str(record.chunk_id),
            document_id=str(record.document_id),
            document_name=record.document_name,
            page_number=record.page_number,
            chunk_ordinal=record.chunk_ordinal,
            section_heading=record.section_heading,
            chunk_text=record.chunk_text,
        )

    @staticmethod
    def _format_upload_citation(citation: UploadedDocumentCitation) -> str:
        heading = (
            f"\nSection: {citation.section_heading}"
            if citation.section_heading
            else ""
        )
        return (
            f"{citation.citation_id}\n"
            "Source Type: User-uploaded document\n"
            f"Document: {citation.document_name}\n"
            f"Page: {citation.page_number}{heading}\n"
            "Document Text:\n"
            f"{citation.chunk_text}"
        )

    def assemble(
        self,
        records: list[ContractClauseRecord],
        upload_records: list[UploadedDocumentChunkRecord] | None = None,
    ) -> EvidencePackage:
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

        upload_by_id: dict[str, UploadedDocumentCitation] = {}
        for record in upload_records or []:
            citation = self._upload_citation(record)
            key = citation.chunk_id
            existing = upload_by_id.get(key)
            if existing is None:
                upload_by_id[key] = citation
            elif existing != citation:
                raise ValueError(
                    f"Conflicting uploaded-document chunks share ID {key}."
                )

        contract_citations = list(citations_by_clause_id.values())
        upload_citations = list(upload_by_id.values())
        if upload_citations:
            citations_list: list[EvidenceCitation] = []
            for index in range(max(len(contract_citations), len(upload_citations))):
                if index < len(contract_citations):
                    citations_list.append(contract_citations[index])
                if index < len(upload_citations):
                    citations_list.append(upload_citations[index])
                if len(citations_list) >= 10:
                    break
            citations = tuple(citations_list[:10])
        else:
            citations = tuple(contract_citations)
        formatted_context = "\n\n".join(
            (
                self._format_citation(citation)
                if isinstance(citation, Citation)
                else self._format_upload_citation(citation)
            )
            for citation in citations
        )
        return EvidencePackage(
            citations=citations,
            formatted_context=formatted_context,
        )
