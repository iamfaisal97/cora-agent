"""Immutable contracts for uploaded-document evidence."""

from __future__ import annotations

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from app.core.types import Sha256Digest


class ExtractedDocumentPage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    page_number: int = Field(ge=1)
    text: str = Field(min_length=1)


class DocumentTextChunk(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    chunk_id: UUID
    document_id: UUID
    page_number: int = Field(ge=1)
    chunk_ordinal: int = Field(ge=0)
    section_heading: str | None = Field(default=None, max_length=500)
    text: str = Field(min_length=1, max_length=20_000)
    plaintext_sha256: Sha256Digest


class UploadedDocumentContext(BaseModel):
    """Server-minted graph reference; never accepted as a browser identity claim."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    document_id: UUID
    owner_user_id: UUID
    thread_id: UUID
    trace_id: UUID
    sanitized_filename: str = Field(min_length=1, max_length=255)
    content_sha256: Sha256Digest


class UploadedDocumentChunkRecord(BaseModel):
    """Vector-free document result safe to pass into evidence assembly."""

    model_config = ConfigDict(extra="forbid", frozen=True, str_strip_whitespace=True)

    chunk_id: UUID
    document_id: UUID
    document_name: str = Field(min_length=1, max_length=255)
    page_number: int = Field(ge=1)
    chunk_ordinal: int = Field(ge=0)
    section_heading: str | None = Field(default=None, max_length=500)
    chunk_text: str = Field(min_length=1, max_length=20_000)
    plaintext_sha256: Sha256Digest

