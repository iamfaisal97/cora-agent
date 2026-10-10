"""Authenticated, bounded PDF upload endpoint."""

from __future__ import annotations

import asyncio
import logging
from uuid import UUID

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status
from openai import OpenAIError

from app.api.models import DocumentUploadResponse
from app.api.routes.chat import ApplicationIdentityRequired, _application_user_id
from app.auth.dependencies import get_authenticated_user
from app.core.config import settings
from app.documents.parser import DocumentPdfError
from app.documents.service import DocumentIngestionService
from app.graph.state import UserContext


logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/v1", tags=["documents"])


async def get_document_ingestion_service() -> DocumentIngestionService:
    return DocumentIngestionService()


@router.post("/documents", response_model=DocumentUploadResponse, status_code=201)
async def upload_document(
    thread_id: UUID = Form(...),
    file: UploadFile = File(...),
    user_context: UserContext = Depends(get_authenticated_user),
    service: DocumentIngestionService = Depends(get_document_ingestion_service),
) -> DocumentUploadResponse:
    try:
        owner_user_id = _application_user_id(user_context)
        content = await file.read(settings.APP_UPLOAD_MAX_BYTES + 1)
        document = await service.ingest(
            owner_user_id=owner_user_id,
            thread_id=thread_id,
            filename=file.filename,
            media_type=file.content_type,
            content=content,
        )
        return DocumentUploadResponse(
            document_id=document.document_id,
            sanitized_filename=document.sanitized_filename,
            status="ready",
            page_count=document.page_count,
            chunk_count=document.chunk_count,
            expires_at=document.expires_at,
        )
    except asyncio.CancelledError:
        raise
    except ApplicationIdentityRequired as exc:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="An active application account is required.",
        ) from exc
    except (DocumentPdfError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(exc),
        ) from exc
    except (OpenAIError, TimeoutError, RuntimeError, OSError) as exc:
        logger.exception("Document ingestion failed closed")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="The document could not be securely processed.",
        ) from exc
    finally:
        await file.close()
