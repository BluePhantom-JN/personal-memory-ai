"""Hybrid memory search API endpoints."""

from __future__ import annotations

from typing import Literal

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
from app.memory.retrieval import normalize_query
from app.schemas.memory import (
    MemorySearchResponse,
    MemoryType,
    SearchFilters,
    normalize_memory_type,
)

router = APIRouter(prefix="/memories", tags=["memories"])

_DB_UNAVAILABLE_EXCEPTIONS = (
    PyMongoError,
    httpx.HTTPError,
    ApiException,
    ResponseHandlingException,
    UnexpectedResponse,
    ConnectionError,
    TimeoutError,
)


@router.get("/search", response_model=MemorySearchResponse)
def search_memories(
    q: str = Query(..., min_length=1, description="Search query (ta / en / ta-en)"),
    top_k: int = Query(default=5, ge=1, le=50, description="Maximum results to return"),
    mode: Literal["hybrid", "dense", "sparse", "keyword"] = Query(
        default="hybrid",
        description="Retrieval mode: hybrid (RRF), dense, sparse, or keyword",
    ),
    language: str | None = Query(
        default=None, description="Optional language filter ('ta', 'en', 'ta-en')"
    ),
    speaker: str | None = Query(default=None, description="Optional speaker filter"),
    memory_type: str | None = Query(
        default=None,
        description="Optional memory type filter ('verified', 'derived', 'uncertain'; 'recorded' normalizes to 'verified')",
    ),
    verified_only: bool = Query(
        default=False, description="Restrict results to source-verified turns/memories"
    ),
    conversation_id: str | None = Query(
        default=None, description="Optional conversation_id filter"
    ),
    source_type: str | None = Query(
        default=None, description="Optional source_type filter ('audio', 'whatsapp')"
    ),
    manager: MemoryManager = Depends(get_memory_manager),
) -> MemorySearchResponse:
    """Search conversational memories using Qdrant hybrid RAG + MongoDB citation hydration."""
    if not normalize_query(q):
        raise HTTPException(
            status_code=422,
            detail="Query parameter 'q' must not be empty or whitespace-only",
        )

    parsed_memory_type: MemoryType | None = None
    if memory_type is not None:
        try:
            parsed_memory_type = normalize_memory_type(memory_type)
        except ValueError as exc:
            raise HTTPException(
                status_code=422,
                detail=f"Invalid memory_type '{memory_type}': expected verified, derived, or uncertain",
            ) from exc

        if parsed_memory_type == MemoryType.GENERATED:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Generated memories cannot be queried as factual memory",
            )

    filters = SearchFilters(
        language=language,
        speaker=speaker,
        memory_type=parsed_memory_type,
        verified_only=verified_only,
        conversation_id=conversation_id,
        source_type=source_type,
    )

    try:
        return manager.search_memories(
            query=q,
            top_k=top_k,
            mode=mode,
            filters=filters,
        )
    except _DB_UNAVAILABLE_EXCEPTIONS as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Memory store unavailable: {exc}",
        ) from exc
