"""Phase 3 grounded chat endpoints (`POST /chat`, `GET /chat/{chat_id}/sources`)."""

from __future__ import annotations

import re

from fastapi import APIRouter, Depends, HTTPException, status
import httpx
from pymongo.errors import PyMongoError
from qdrant_client.http.exceptions import (
    ApiException,
    ResponseHandlingException,
    UnexpectedResponse,
)

from app.api.deps import get_chat_service
from app.intelligence.chat_service import ChatService
from app.intelligence.llm import LLMConfigurationError, LLMUnavailableError
from app.schemas.chat import ChatRequest, ChatResponse, ChatSourcesResponse
from app.schemas.memory import MemoryType

router = APIRouter(prefix="/chat", tags=["chat"])

_CHAT_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
_DB_UNAVAILABLE_EXCEPTIONS = (
    PyMongoError,
    httpx.HTTPError,
    ApiException,
    ResponseHandlingException,
    UnexpectedResponse,
    ConnectionError,
    TimeoutError,
)


@router.post("", response_model=ChatResponse)
def post_chat(
    request: ChatRequest,
    chat_service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Answer a Tamil, English, or mixed query using Phase 2 RAG + personality + validator."""
    if request.filters is not None and request.filters.memory_type == MemoryType.GENERATED:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Generated memories cannot be queried as factual memory",
        )

    try:
        return chat_service.chat(request)
    except ValueError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except LLMConfigurationError as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=str(exc),
        ) from exc
    except LLMUnavailableError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(exc),
        ) from exc
    except _DB_UNAVAILABLE_EXCEPTIONS as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Memory store unavailable: {exc}",
        ) from exc


@router.get("/{chat_id}/sources", response_model=ChatSourcesResponse)
def get_chat_sources(
    chat_id: str,
    chat_service: ChatService = Depends(get_chat_service),
) -> ChatSourcesResponse:
    """Inspect exact original memory sources backing a persisted AI-generated chat reply."""
    if not _CHAT_ID_PATTERN.fullmatch(chat_id):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid chat_id format.",
        )

    try:
        result = chat_service.get_chat_sources(chat_id)
    except _DB_UNAVAILABLE_EXCEPTIONS as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Chat history store unavailable: {exc}",
        ) from exc

    if result is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Chat record '{chat_id}' not found.",
        )
    return result
