"""Validated contracts for the ``contract_clauses`` retrieval table."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.types import SensitivityLevel


def _normalize_governed_departments(values: list[str]) -> list[str]:
    normalized = list(dict.fromkeys(value for value in values if value))
    if not normalized:
        raise ValueError(
            "Governed department scope cannot be empty; use ['*'] explicitly "
            "for unrestricted access"
        )
    if "*" in normalized and normalized != ["*"]:
        raise ValueError("'*' cannot be combined with named departments")
    return normalized


class RetrievalToolInput(BaseModel):
    """Agent-visible business filters accepted by retrieval tools."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=8_000)
    clause_types: list[str] = Field(default_factory=list, max_length=20)
    document_ids: list[str] = Field(default_factory=list, max_length=100)
    filenames: list[str] = Field(default_factory=list, max_length=100)
    metadata_filters: dict[str, str] = Field(default_factory=dict, max_length=10)
    vendors: list[str] | None = Field(default=None, max_length=20)
    expiring_before: date | None = Field(default=None)
    limit: int = Field(default=10, ge=1, le=50)

    @field_validator("clause_types", "document_ids", "filenames", "vendors")
    @classmethod
    def _remove_empty_values(cls, values: list[str] | None) -> list[str] | None:
        if values is None:
            return None
        return list(dict.fromkeys(value for value in values if value))

    @field_validator("metadata_filters")
    @classmethod
    def _validate_metadata_filters(cls, value: dict[str, str]) -> dict[str, str]:
        if any(not key or not item for key, item in value.items()):
            raise ValueError("metadata filter keys and values must be non-empty")
        return value


class GovernedRetrievalScope(BaseModel):
    """Authorization constraints minted by Governance and hidden from agents."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    allowed_departments: list[str] = Field(max_length=50)
    max_sensitivity: SensitivityLevel

    @field_validator("allowed_departments")
    @classmethod
    def _validate_departments(cls, values: list[str]) -> list[str]:
        return _normalize_governed_departments(values)


class GovernedRetrievalRequest(RetrievalToolInput):
    """Internal request consumed only after Governance resolves access scope."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    allowed_departments: list[str] = Field(max_length=50)
    max_sensitivity: SensitivityLevel

    @field_validator("allowed_departments")
    @classmethod
    def _validate_departments(cls, values: list[str]) -> list[str]:
        return _normalize_governed_departments(values)


class ContractClauseRecord(BaseModel):
    """A retrieval-safe projection of one ``contract_clauses`` database row.

    The table's ``embedding vector(1024)`` is deliberately not selected or
    exposed downstream. ``distance`` is populated only by semantic retrieval.
    """

    model_config = ConfigDict(extra="forbid")

    id: int
    document_id: str
    filename: str
    document_name: str | None
    clause_type: str
    clause_text: str
    answer_label: str | None
    source_row: int
    source_column: str
    metadata: dict[str, Any]
    created_at: datetime
    distance: float | None = None


class ContractClauseEmbeddingRecord(ContractClauseRecord):
    """Full schema model for administrative/internal uses only."""

    embedding: list[float] = Field(min_length=1024, max_length=1024)


SearchMode = Literal["structured", "semantic", "lexical", "hybrid"]
