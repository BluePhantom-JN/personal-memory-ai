"""High-level orchestrator for MongoDB + Qdrant conversational memory & hybrid RAG."""

from __future__ import annotations

from collections import defaultdict
from threading import Lock
from typing import Any, Callable, Mapping, Sequence

from tqdm import tqdm

from app.core.config import Settings, get_settings
from app.database.mongodb import MongoStore, create_mongo_store
from app.database.qdrant import QdrantVectorStore
from app.memory.chunking import chunk_conversation_segments
from app.memory.embeddings import BaseEmbedder, create_embedder
from app.memory.retrieval import HybridRetriever
from app.memory.tanglish import TanglishConverter, is_tanglish
from app.schemas.memory import (
    ConversationDetailResponse,
    ConversationListResponse,
    ConversationRecord,
    ConversationSummary,
    MemoryRecord,
    MemorySearchResponse,
    MemoryType,
    PersonalityObservationRecord,
    SearchFilters,
    SegmentRecord,
    TurnRecord,
    normalize_memory_type,
)


def _coerce_conversation_record(
    conv: ConversationRecord | Mapping[str, Any] | None,
) -> ConversationRecord | None:
    if conv is None:
        return None
    if isinstance(conv, ConversationRecord):
        return conv
    return ConversationRecord.model_validate(dict(conv))


def _coerce_memory_record(mem: MemoryRecord | Mapping[str, Any]) -> MemoryRecord:
    if isinstance(mem, MemoryRecord):
        return mem
    return MemoryRecord.model_validate(dict(mem))


class MemoryManager:
    """Coordinates MongoDB source-of-truth, Qdrant hybrid index, embedder, and retriever."""

    def __init__(
        self,
        mongo: MongoStore,
        qdrant: QdrantVectorStore,
        embedder: BaseEmbedder,
        *,
        chunk_min_turns: int = 3,
        chunk_max_turns: int = 8,
        chunk_overlap_turns: int = 2,
        min_dense_score: float = 0.25,
        min_sparse_score: float = 0.15,
        min_hybrid_score: float = 0.0,
        prefetch_limit: int = 20,
        relevant_dense_score: float = 0.0,
        relevant_sparse_score: float = 0.0,
        convert_tanglish: bool = False,
        reranker: Callable[[str, list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
    ) -> None:
        self.mongo = mongo
        self.qdrant = qdrant
        self.embedder = embedder
        self.chunk_min_turns = chunk_min_turns
        self.chunk_max_turns = chunk_max_turns
        self.chunk_overlap_turns = chunk_overlap_turns
        self._tanglish: TanglishConverter | None = None
        self._tanglish_lock = Lock()
        self.retriever = HybridRetriever(
            mongo=mongo,
            qdrant=qdrant,
            embedder=embedder,
            reranker=reranker,
            min_dense_score=min_dense_score,
            min_sparse_score=min_sparse_score,
            min_hybrid_score=min_hybrid_score,
            prefetch_limit=prefetch_limit,
            relevant_dense_score=relevant_dense_score,
            relevant_sparse_score=relevant_sparse_score,
            query_converter=self._convert_tanglish if convert_tanglish else None,
        )

    def _convert_tanglish(self, query: str) -> tuple[str | None, bool]:
        """Tamil-script query, and whether to search the original text as well.

        Uses this persona's own words, collected on the first Tanglish search.
        """
        if not is_tanglish(query):
            return None, False
        with self._tanglish_lock:
            if self._tanglish is None:
                self._tanglish = TanglishConverter(self.mongo.iter_segment_texts())
            converter = self._tanglish
        return converter.convert(query), converter.has_latin_turns

    @classmethod
    def from_settings(
        cls,
        settings: Settings | None = None,
        *,
        use_in_memory: bool = False,
        embedder: BaseEmbedder | None = None,
    ) -> MemoryManager:
        """Build a MemoryManager from Settings without silent fallback for live URIs.

        Pass `embedder` to share one loaded model between managers.
        """
        cfg = settings or get_settings()
        if use_in_memory:
            mongo = create_mongo_store("memory://", cfg.mongodb_db_name)
            qdrant = QdrantVectorStore(
                url=":memory:",
                collection_name=cfg.qdrant_collection,
                dense_dim=cfg.embedding_dense_dim,
                dense_vector_name=cfg.qdrant_dense_vector_name,
                sparse_vector_name=cfg.qdrant_sparse_vector_name,
                timeout=cfg.qdrant_timeout_seconds,
            )
        else:
            mongo = create_mongo_store(
                cfg.mongodb_uri,
                cfg.mongodb_db_name,
                server_selection_timeout_ms=cfg.mongodb_server_selection_timeout_ms,
            )
            qdrant = QdrantVectorStore(
                url=cfg.qdrant_url,
                collection_name=cfg.qdrant_collection,
                dense_dim=cfg.embedding_dense_dim,
                dense_vector_name=cfg.qdrant_dense_vector_name,
                sparse_vector_name=cfg.qdrant_sparse_vector_name,
                timeout=cfg.qdrant_timeout_seconds,
            )

        embedder = embedder or create_embedder(
            backend=cfg.embedding_backend,
            model_name=cfg.embedding_model,
            dense_dim=cfg.embedding_dense_dim,
            use_fp16=cfg.embedding_use_fp16,
        )
        return cls(
            mongo=mongo,
            qdrant=qdrant,
            embedder=embedder,
            chunk_min_turns=cfg.chunk_min_turns,
            chunk_max_turns=cfg.chunk_max_turns,
            chunk_overlap_turns=cfg.chunk_overlap_turns,
            min_dense_score=cfg.retrieval_min_dense_score,
            min_sparse_score=cfg.retrieval_min_sparse_score,
            min_hybrid_score=cfg.retrieval_min_hybrid_score,
            prefetch_limit=cfg.retrieval_rrf_prefetch_limit,
            relevant_dense_score=cfg.retrieval_relevant_dense_score,
            relevant_sparse_score=cfg.retrieval_relevant_sparse_score,
            convert_tanglish=cfg.retrieval_convert_tanglish,
        )

    def index_conversation(
        self,
        conversation_id: str,
        conversation: ConversationRecord | Mapping[str, Any] | None = None,
        segments: Sequence[SegmentRecord | Mapping[str, Any]] | None = None,
        *,
        show_progress: bool = False,
    ) -> int:
        """Delete stale chunks for a conversation, re-chunk non-generated turns, and index."""
        self.qdrant.delete_conversation_chunks(conversation_id)

        raw_conv = (
            conversation
            if conversation is not None
            else self.mongo.get_conversation(conversation_id)
        )
        conv_record = _coerce_conversation_record(raw_conv)
        if conv_record is not None and conv_record.memory_type == MemoryType.GENERATED:
            return 0

        raw_segments = (
            list(segments)
            if segments is not None
            else self.mongo.get_segments_by_conversation(conversation_id)
        )
        if not raw_segments:
            return 0

        chunks = chunk_conversation_segments(
            raw_segments,
            min_turns=self.chunk_min_turns,
            max_turns=self.chunk_max_turns,
            overlap_turns=self.chunk_overlap_turns,
            conversation=conv_record,
        )
        if not chunks:
            return 0

        encoded = self.embedder.encode_documents(
            [chunk.text for chunk in chunks],
            show_progress=show_progress,
        )
        dense_vectors = [item.dense for item in encoded]
        sparse_vectors = [item.sparse for item in encoded]
        return self.qdrant.upsert_chunks(
            chunks,
            dense_vectors,
            sparse_vectors,
            show_progress=show_progress,
        )

    def index_memories(
        self,
        memories: Sequence[MemoryRecord | Mapping[str, Any]],
        *,
        show_progress: bool = False,
    ) -> int:
        """Embed and upsert non-generated MemoryRecord items into Qdrant."""
        if not memories:
            return 0

        eligible: list[MemoryRecord] = []
        for raw_mem in memories:
            if isinstance(raw_mem, Mapping):
                raw_mt = raw_mem.get("memory_type")
                if raw_mt is not None and normalize_memory_type(raw_mt) == MemoryType.GENERATED:
                    continue
            mem = _coerce_memory_record(raw_mem)
            if mem.memory_type == MemoryType.GENERATED:
                continue
            eligible.append(mem)

        if not eligible:
            return 0

        encoded = self.embedder.encode_documents(
            [mem.description for mem in eligible],
            show_progress=show_progress,
        )
        dense_vectors = [item.dense for item in encoded]
        sparse_vectors = [item.sparse for item in encoded]
        return self.qdrant.upsert_memories(
            eligible,
            dense_vectors,
            sparse_vectors,
            show_progress=show_progress,
        )

    def ingest_dataset(
        self,
        conversations: Sequence[ConversationRecord | Mapping[str, Any]],
        segments: Sequence[SegmentRecord | Mapping[str, Any]],
        memories: Sequence[MemoryRecord | Mapping[str, Any]] = (),
        observations: Sequence[PersonalityObservationRecord | Mapping[str, Any]] = (),
        *,
        show_progress: bool = True,
    ) -> dict[str, int]:
        """Upsert all 4 collections into MongoDB and index chunks + memories into Qdrant."""
        self.mongo.ensure_indexes()
        self.qdrant.ensure_collection(recreate=False)

        conv_records = [
            c if isinstance(c, ConversationRecord) else ConversationRecord.model_validate(dict(c))
            for c in conversations
        ]
        seg_records = [
            s if isinstance(s, SegmentRecord) else SegmentRecord.model_validate(dict(s))
            for s in segments
        ]
        mem_records = [_coerce_memory_record(m) for m in memories]
        obs_records = [
            o
            if isinstance(o, PersonalityObservationRecord)
            else PersonalityObservationRecord.model_validate(dict(o))
            for o in observations
        ]

        conv_count = self.mongo.upsert_conversations(
            conv_records, show_progress=show_progress
        )
        seg_count = self.mongo.upsert_segments(
            seg_records, show_progress=show_progress
        )
        self._tanglish = None  # new turns may bring new words
        mem_count = self.mongo.upsert_memories(
            mem_records, show_progress=show_progress
        )
        obs_count = self.mongo.upsert_personality_observations(
            obs_records, show_progress=show_progress
        )

        conv_map = {c.conversation_id: c for c in conv_records}
        segs_by_conv: dict[str, list[SegmentRecord]] = defaultdict(list)
        for seg in seg_records:
            segs_by_conv[seg.conversation_id].append(seg)

        all_conv_ids = list(
            dict.fromkeys([*conv_map.keys(), *segs_by_conv.keys()])
        )
        chunks_indexed = 0
        with tqdm(
            all_conv_ids,
            desc="Chunking & indexing conversations",
            unit="conv",
            dynamic_ncols=True,
            disable=not show_progress,
        ) as pbar:
            for cid in pbar:
                chunks_indexed += self.index_conversation(
                    cid,
                    conversation=conv_map.get(cid),
                    segments=segs_by_conv.get(cid, []),
                    show_progress=False,
                )
                pbar.set_postfix(chunks=chunks_indexed, refresh=False)

        memories_indexed = self.index_memories(mem_records, show_progress=show_progress)

        return {
            "conversations": conv_count,
            "segments": seg_count,
            "memories": mem_count,
            "personality_observations": obs_count,
            "chunks_indexed": chunks_indexed,
            "memories_indexed": memories_indexed,
        }

    def search_memories(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        filters: SearchFilters | Mapping[str, Any] | None = None,
    ) -> MemorySearchResponse:
        return self.retriever.search(
            query=query,
            top_k=top_k,
            mode=mode,
            filters=filters,
        )

    def list_conversations(
        self,
        limit: int = 20,
        offset: int = 0,
        source_type: str | None = None,
        language: str | None = None,
        speaker: str | None = None,
        verified: bool | None = None,
    ) -> ConversationListResponse:
        docs, total = self.mongo.list_conversations(
            limit=limit,
            offset=offset,
            source_type=source_type,
            language=language,
            speaker=speaker,
            verified=verified,
        )
        items = [ConversationSummary.model_validate(doc) for doc in docs]
        return ConversationListResponse(
            items=items,
            total=total,
            limit=limit,
            offset=offset,
        )

    def get_conversation_detail(
        self, conversation_id: str
    ) -> ConversationDetailResponse | None:
        conv_doc = self.mongo.get_conversation(conversation_id)
        if conv_doc is None:
            return None
        seg_docs = self.mongo.get_segments_by_conversation(conversation_id)
        return ConversationDetailResponse(
            conversation=ConversationSummary.model_validate(conv_doc),
            turns=[TurnRecord.model_validate(seg) for seg in seg_docs],
        )

    def record_memory(self, memory: MemoryRecord | Mapping[str, Any]) -> MemoryRecord:
        """Persist a MemoryRecord to MongoDB and index to Qdrant unless GENERATED."""
        mem = _coerce_memory_record(memory)
        self.mongo.upsert_memories([mem])
        if mem.memory_type != MemoryType.GENERATED:
            self.index_memories([mem])
        return mem

    def close(self) -> None:
        self.mongo.close()
        self.qdrant.close()
