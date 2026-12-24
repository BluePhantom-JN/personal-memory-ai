"""Conversation listing and detail endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
import httpx
from pymongo.errors import PyMongoError
from qdrant_client.http.exceptions import (
    ApiException,
    ResponseHandlingException,
    UnexpectedResponse,
)

from app.api.deps import get_memory_manager
from app.memory.memory_manager import MemoryManager
from app.schemas.memory import ConversationDetailResponse, ConversationListResponse

router = APIRouter(prefix="/conversations", tags=["conversations"])

_DB_UNAVAILABLE_EXCEPTIONS = (
    PyMongoError,
    httpx.HTTPError,
    ApiException,
    ResponseHandlingException,
    UnexpectedResponse,
    ConnectionError,
    TimeoutError,
)


@router.get("", response_model=ConversationListResponse)
def list_conversations(
    limit: int = Query(default=20, ge=1, le=100, description="Max items per page"),
    offset: int = Query(default=0, ge=0, description="Pagination offset"),
    source_type: str | None = Query(
        default=None, description="Filter by source_type ('audio' or 'whatsapp')"
    ),
    language: str | None = Query(
        default=None, description="Filter by language ('ta', 'en', 'ta-en')"
    ),
    speaker: str | None = Query(default=None, description="Filter by speaker name"),
    verified: bool | None = Query(
        default=None, description="Filter by verification status"
    ),
    manager: MemoryManager = Depends(get_memory_manager),
) -> ConversationListResponse:
    """List stored conversations from MongoDB with pagination and optional filters."""
    try:
        return manager.list_conversations(
            limit=limit,
            offset=offset,
            source_type=source_type,
            language=language,
            speaker=speaker,
            verified=verified,
        )
    except _DB_UNAVAILABLE_EXCEPTIONS as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Memory store unavailable: {exc}",
        ) from exc


@router.get("/{conversation_id}", response_model=ConversationDetailResponse)
def get_conversation_detail(
    conversation_id: str,
    manager: MemoryManager = Depends(get_memory_manager),
) -> ConversationDetailResponse:
    """Return a single conversation and its ordered turns."""
    try:
        detail = manager.get_conversation_detail(conversation_id)
    except _DB_UNAVAILABLE_EXCEPTIONS as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Memory store unavailable: {exc}",
        ) from exc

    if detail is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Conversation '{conversation_id}' not found",
        )
    return detail
