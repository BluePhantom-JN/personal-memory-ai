"""Qdrant hybrid (dense + sparse) vector store adapter."""

from __future__ import annotations

import contextlib
import threading
from typing import Any, Mapping, Sequence
import uuid

from qdrant_client import QdrantClient, models
from tqdm import tqdm

from app.schemas.memory import (
    ConversationChunk,
    MemoryRecord,
    MemoryType,
    SearchFilters,
    SparseEmbedding,
    normalize_memory_type,
)


def _to_qdrant_sparse(
    sparse_vec: SparseEmbedding | models.SparseVector | Mapping[str, Any] | None,
) -> models.SparseVector | None:
    if sparse_vec is None:
        return None
    if isinstance(sparse_vec, models.SparseVector):
        return sparse_vec
    if isinstance(sparse_vec, SparseEmbedding):
        return models.SparseVector(
            indices=list(sparse_vec.indices),
            values=list(sparse_vec.values),
        )
    if isinstance(sparse_vec, Mapping):
        return models.SparseVector(
            indices=[int(i) for i in sparse_vec.get("indices", [])],
            values=[float(v) for v in sparse_vec.get("values", [])],
        )
    raise TypeError(f"Unsupported sparse vector type: {type(sparse_vec).__name__}")


def _extract_filter_values(
    filters: SearchFilters | Mapping[str, Any] | None,
) -> SearchFilters | None:
    if filters is None:
        return None
    if isinstance(filters, SearchFilters):
        return filters
    return SearchFilters.model_validate(dict(filters))


def _is_local_qdrant_client(client: Any, url: str) -> bool:
    """Return True if client uses non-thread-safe local/in-memory storage."""
    if url == ":memory:":
        return True
    inner = getattr(client, "_client", None)
    if inner is None:
        return False
    try:
        from qdrant_client.local.qdrant_local import QdrantLocal

        return isinstance(inner, QdrantLocal)
    except ImportError:
        return type(inner).__name__ == "QdrantLocal"


class QdrantVectorStore:
    """Qdrant vector store supporting dense, sparse, and RRF hybrid search."""

    def __init__(
        self,
        url: str = "http://127.0.0.1:6333",
        collection_name: str = "mother_ai_memories",
        dense_dim: int = 1024,
        dense_vector_name: str = "dense",
        sparse_vector_name: str = "sparse",
        timeout: float = 5.0,
        client: QdrantClient | None = None,
    ) -> None:
        self.url = url
        self.collection_name = collection_name
        self.dense_dim = dense_dim
        self.dense_vector_name = dense_vector_name
        self.sparse_vector_name = sparse_vector_name
        self.timeout = timeout
        self._owns_client = client is None

        if client is not None:
            self.client = client
        elif url == ":memory:":
            self.client = QdrantClient(":memory:")
        else:
            self.client = QdrantClient(url=url, timeout=timeout)

        # QdrantLocal (:memory: / local path) is not thread-safe across concurrent
        # readers/writers; synchronize local calls while leaving remote HTTP unserialized.
        self._lock: Any = (
            threading.RLock()
            if _is_local_qdrant_client(self.client, self.url)
            else contextlib.nullcontext()
        )

    @staticmethod
    def chunk_point_id(chunk_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))

    @staticmethod
    def memory_point_id(memory_id: str) -> str:
        return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"memory:{memory_id}"))

    def ensure_collection(self, recreate: bool = False) -> None:
        with self._lock:
            exists = self.client.collection_exists(self.collection_name)
            if recreate and exists:
                self.client.delete_collection(self.collection_name)
                exists = False

            if not exists:
                self.client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config={
                        self.dense_vector_name: models.VectorParams(
                            size=self.dense_dim,
                            distance=models.Distance.COSINE,
                        )
                    },
                    sparse_vectors_config={
                        self.sparse_vector_name: models.SparseVectorParams()
                    },
                )

    def delete_conversation_chunks(self, conversation_id: str) -> None:
        with self._lock:
            if not self.client.collection_exists(self.collection_name):
                return
            self.client.delete(
                collection_name=self.collection_name,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[
                            models.FieldCondition(
                                key="conversation_id",
                                match=models.MatchValue(value=conversation_id),
                            ),
                            models.FieldCondition(
                                key="record_kind",
                                match=models.MatchValue(value="chunk"),
                            ),
                        ]
                    )
                ),
                wait=True,
            )

    def _upsert_points_batched(
        self,
        points: list[models.PointStruct],
        *,
        batch_size: int,
        desc: str,
        show_progress: bool,
    ) -> int:
        step = max(1, batch_size)
        with self._lock:
            self.ensure_collection(recreate=False)
            with tqdm(
                total=len(points),
                desc=desc,
                unit="point",
                leave=False,
                dynamic_ncols=True,
                disable=not show_progress,
            ) as pbar:
                for i in range(0, len(points), step):
                    batch = points[i : i + step]
                    self.client.upsert(
                        collection_name=self.collection_name,
                        points=batch,
                        wait=True,
                    )
                    pbar.update(len(batch))
        return len(points)

    def upsert_chunks(
        self,
        chunks: Sequence[ConversationChunk | Mapping[str, Any]],
        dense_vectors: Sequence[Sequence[float]],
        sparse_vectors: Sequence[
            SparseEmbedding | models.SparseVector | Mapping[str, Any]
        ],
        batch_size: int = 64,
        *,
        show_progress: bool = False,
    ) -> int:
        if len(chunks) != len(dense_vectors) or len(chunks) != len(sparse_vectors):
            raise ValueError(
                "chunks, dense_vectors, and sparse_vectors must have equal length"
            )
        if not chunks:
            return 0

        points: list[models.PointStruct] = []
        for raw_chunk, dense_vec, sparse_vec in zip(
            chunks, dense_vectors, sparse_vectors
        ):
            chunk = (
                raw_chunk
                if isinstance(raw_chunk, ConversationChunk)
                else ConversationChunk.model_validate(dict(raw_chunk))
            )
            if chunk.memory_type == MemoryType.GENERATED:
                raise ValueError(
                    f"Refusing to index generated chunk '{chunk.chunk_id}' into Qdrant"
                )
            dense_list = [float(x) for x in dense_vec]
            if len(dense_list) != self.dense_dim:
                raise ValueError(
                    f"Dense vector dim {len(dense_list)} != expected {self.dense_dim}"
                )
            q_sparse = _to_qdrant_sparse(sparse_vec)
            if q_sparse is None:
                q_sparse = models.SparseVector(indices=[], values=[])

            payload = {
                "record_kind": "chunk",
                "memory_id": None,
                "category": None,
                "chunk_id": chunk.chunk_id,
                "conversation_id": chunk.conversation_id,
                "segment_ids": list(chunk.segment_ids),
                "speakers": list(chunk.speakers),
                "language": chunk.language,
                "memory_type": chunk.memory_type.value,
                "source_verified": bool(chunk.source_verified),
                "source_type": chunk.source_type,
                "date": chunk.date,
                "time": chunk.time,
                "start_time": chunk.start_time,
                "end_time": chunk.end_time,
                "start_timestamp": chunk.start_timestamp,
                "end_timestamp": chunk.end_timestamp,
                "topic": chunk.topic,
                "mother_turns": chunk.mother_turns,
                "turn_count": chunk.turn_count,
                "text": chunk.text,
            }
            points.append(
                models.PointStruct(
                    id=self.chunk_point_id(chunk.chunk_id),
                    vector={
                        self.dense_vector_name: dense_list,
                        self.sparse_vector_name: q_sparse,
                    },
                    payload=payload,
                )
            )

        return self._upsert_points_batched(
            points,
            batch_size=batch_size,
            desc="Qdrant upsert (chunks)",
            show_progress=show_progress,
        )

    def upsert_memories(
        self,
        memories: Sequence[MemoryRecord | Mapping[str, Any]],
        dense_vectors: Sequence[Sequence[float]],
        sparse_vectors: Sequence[
            SparseEmbedding | models.SparseVector | Mapping[str, Any]
        ],
        batch_size: int = 64,
        *,
        show_progress: bool = False,
    ) -> int:
        if len(memories) != len(dense_vectors) or len(memories) != len(sparse_vectors):
            raise ValueError(
                "memories, dense_vectors, and sparse_vectors must have equal length"
            )
        if not memories:
            return 0

        points: list[models.PointStruct] = []
        for raw_mem, dense_vec, sparse_vec in zip(
            memories, dense_vectors, sparse_vectors
        ):
            mem = (
                raw_mem
                if isinstance(raw_mem, MemoryRecord)
                else MemoryRecord.model_validate(dict(raw_mem))
            )
            if mem.memory_type == MemoryType.GENERATED:
                raise ValueError(
                    f"Refusing to index generated memory '{mem.memory_id}' into Qdrant"
                )
            dense_list = [float(x) for x in dense_vec]
            if len(dense_list) != self.dense_dim:
                raise ValueError(
                    f"Dense vector dim {len(dense_list)} != expected {self.dense_dim}"
                )
            q_sparse = _to_qdrant_sparse(sparse_vec)
            if q_sparse is None:
                q_sparse = models.SparseVector(indices=[], values=[])

            payload = {
                "record_kind": "memory",
                "memory_id": mem.memory_id,
                "category": mem.category,
                "chunk_id": f"memory:{mem.memory_id}",
                "conversation_id": mem.source_conversation,
                "segment_ids": list(mem.source_segments),
                "speakers": list(mem.people),
                "language": mem.language,
                "memory_type": mem.memory_type.value,
                "source_verified": mem.memory_type == MemoryType.VERIFIED,
                "source_type": "memory",
                "date": mem.date,
                "time": None,
                "start_time": None,
                "end_time": None,
                "start_timestamp": mem.date,
                "end_timestamp": mem.date,
                "topic": mem.category,
                "mother_turns": 0,
                "turn_count": len(mem.source_segments),
                "confidence": mem.confidence,
                "text": mem.description,
            }
            points.append(
                models.PointStruct(
                    id=self.memory_point_id(mem.memory_id),
                    vector={
                        self.dense_vector_name: dense_list,
                        self.sparse_vector_name: q_sparse,
                    },
                    payload=payload,
                )
            )

        return self._upsert_points_batched(
            points,
            batch_size=batch_size,
            desc="Qdrant upsert (memories)",
            show_progress=show_progress,
        )

    def _build_filter(
        self, filters: SearchFilters | None
    ) -> models.Filter:
        must_not: list[models.Condition] = [
            models.FieldCondition(
                key="memory_type",
                match=models.MatchValue(value=MemoryType.GENERATED.value),
            )
        ]
        must: list[models.Condition] = []

        if filters is not None:
            if filters.memory_type == MemoryType.GENERATED:
                raise ValueError(
                    "Generated memories cannot be queried as factual memory"
                )
            if filters.language:
                must.append(
                    models.FieldCondition(
                        key="language",
                        match=models.MatchValue(value=filters.language),
                    )
                )
            if filters.speaker:
                must.append(
                    models.FieldCondition(
                        key="speakers",
                        match=models.MatchValue(value=filters.speaker),
                    )
                )
            if filters.memory_type is not None:
                normalized_mt = normalize_memory_type(filters.memory_type).value
                must.append(
                    models.FieldCondition(
                        key="memory_type",
                        match=models.MatchValue(value=normalized_mt),
                    )
                )
            if filters.verified_only:
                must.append(
                    models.FieldCondition(
                        key="source_verified",
                        match=models.MatchValue(value=True),
                    )
                )
            if filters.conversation_id:
                must.append(
                    models.FieldCondition(
                        key="conversation_id",
                        match=models.MatchValue(value=filters.conversation_id),
                    )
                )
            if filters.source_type:
                must.append(
                    models.FieldCondition(
                        key="source_type",
                        match=models.MatchValue(value=filters.source_type),
                    )
                )

        return models.Filter(must=must or None, must_not=must_not)

    def search(
        self,
        dense_vector: Sequence[float] | None,
        sparse_vector: SparseEmbedding | models.SparseVector | Mapping[str, Any] | None = None,
        mode: str = "hybrid",
        top_k: int = 5,
        filters: SearchFilters | Mapping[str, Any] | None = None,
        prefetch_limit: int = 20,
        with_vectors: bool = True,
        extra_queries: Sequence[tuple[Sequence[float], SparseEmbedding]] = (),
    ) -> list[dict[str, Any]]:
        """Search one query; hybrid mode also fuses in `extra_queries`, other wordings of it."""
        normalized_mode = mode.strip().lower()
        if normalized_mode == "keyword":
            normalized_mode = "sparse"
        if normalized_mode not in {"hybrid", "dense", "sparse"}:
            raise ValueError(f"Unsupported search mode: {mode!r}")

        if top_k <= 0:
            return []

        parsed_filters = _extract_filter_values(filters)
        q_filter = self._build_filter(parsed_filters)

        q_sparse = _to_qdrant_sparse(sparse_vector)
        has_sparse = q_sparse is not None and len(q_sparse.indices) > 0

        if normalized_mode == "sparse" and not has_sparse:
            return []

        dense_list = [float(x) for x in dense_vector] if dense_vector is not None else None
        if normalized_mode in {"hybrid", "dense"} and not dense_list:
            if normalized_mode == "dense" or not has_sparse:
                return []

        with self._lock:
            if not self.client.collection_exists(self.collection_name):
                return []

            if normalized_mode == "hybrid" and has_sparse and dense_list:
                limit_each = max(prefetch_limit, top_k)
                searches: list[tuple[Any, str]] = [
                    (dense_list, self.dense_vector_name),
                    (q_sparse, self.sparse_vector_name),
                ]
                for extra_dense, extra_sparse in extra_queries:
                    searches.append(([float(x) for x in extra_dense], self.dense_vector_name))
                    extra = _to_qdrant_sparse(extra_sparse)
                    if extra is not None and extra.indices:
                        searches.append((extra, self.sparse_vector_name))
                response = self.client.query_points(
                    collection_name=self.collection_name,
                    prefetch=[
                        models.Prefetch(
                            query=vector, using=name, filter=q_filter, limit=limit_each
                        )
                        for vector, name in searches
                    ],
                    query=models.FusionQuery(fusion=models.Fusion.RRF),
                    limit=top_k,
                    with_payload=True,
                    with_vectors=with_vectors,
                )
            elif normalized_mode in {"hybrid", "dense"} and dense_list:
                response = self.client.query_points(
                    collection_name=self.collection_name,
                    query=dense_list,
                    using=self.dense_vector_name,
                    query_filter=q_filter,
                    limit=top_k,
                    with_payload=True,
                    with_vectors=with_vectors,
                )
            else:
                response = self.client.query_points(
                    collection_name=self.collection_name,
                    query=q_sparse,
                    using=self.sparse_vector_name,
                    query_filter=q_filter,
                    limit=top_k,
                    with_payload=True,
                    with_vectors=with_vectors,
                )

        hits: list[dict[str, Any]] = []
        for point in response.points:
            vec_out: dict[str, Any] | None = None
            if with_vectors and isinstance(point.vector, dict):
                vec_out = {}
                if self.dense_vector_name in point.vector:
                    vec_out[self.dense_vector_name] = [
                        float(x) for x in point.vector[self.dense_vector_name]
                    ]
                if self.sparse_vector_name in point.vector:
                    sv = point.vector[self.sparse_vector_name]
                    vec_out[self.sparse_vector_name] = {
                        "indices": [int(i) for i in sv.indices],
                        "values": [float(v) for v in sv.values],
                    }

            hits.append(
                {
                    "id": str(point.id),
                    "score": float(point.score),
                    "payload": dict(point.payload or {}),
                    "vector": vec_out,
                }
            )
        return hits

    def close(self) -> None:
        if self._owns_client and hasattr(self.client, "close"):
            with self._lock:
                self.client.close()
