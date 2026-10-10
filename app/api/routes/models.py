"""Public list of the chat models a user may select."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.models import ChatModelOption
from app.auth.dependencies import get_authenticated_user
from app.core.config import settings
from app.graph.state import UserContext

router = APIRouter(prefix="/api/v1", tags=["models"])


@router.get("/models", response_model=list[ChatModelOption])
async def list_models(
    _user_context: UserContext = Depends(get_authenticated_user),
) -> list[ChatModelOption]:
    """Selectable models, default first. Keys and endpoints never leave the server."""
    return [ChatModelOption(**option) for option in settings.model_options()]
