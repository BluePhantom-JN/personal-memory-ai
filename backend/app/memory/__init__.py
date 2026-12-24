"""Conversational memory engine: chunking, hybrid embeddings, retrieval, and loader."""

from app.memory.chunking import chunk_conversation_segments
from app.memory.embeddings import (
    BaseEmbedder,
    BGEM3Embedder,
    EmbeddingOutput,
    LocalMultilingualEmbedder,
    create_embedder,
)
from app.memory.loader import load_curated_dataset, load_into_manager
from app.memory.memory_manager import MemoryManager
from app.memory.retrieval import HybridRetriever, normalize_query

__all__ = [
    "BGEM3Embedder",
    "BaseEmbedder",
    "EmbeddingOutput",
    "HybridRetriever",
    "LocalMultilingualEmbedder",
    "MemoryManager",
    "chunk_conversation_segments",
    "create_embedder",
    "load_curated_dataset",
    "load_into_manager",
    "normalize_query",
]
