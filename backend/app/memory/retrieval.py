"""Hybrid retrieval engine with mode-aware abstention and MongoDB citation hydration."""

from __future__ import annotations

import math
import re
from typing import Any, Callable, Mapping, Sequence
import unicodedata

from app.database.mongodb import MongoStore
from app.database.qdrant import QdrantVectorStore
from app.ingestion.text_processor import detect_language
from app.memory.embeddings import BaseEmbedder
from app.schemas.memory import (
    MemoryCitation,
    MemorySearchResponse,
    MemorySearchResult,
    MemoryType,
    SearchFilters,
    SparseEmbedding,
    TurnRecord,
    normalize_memory_type,
)

_ZERO_WIDTH_RE = re.compile(r"[\ufeff\u200b\u200c\u200d\u200e\u200f\u2060]")
_VALID_MODES = {"hybrid", "dense", "sparse", "keyword"}


def normalize_query(query: str) -> str:
    """Normalize query whitespace and strip BOM/zero-width marks while keeping Tamil/Latin intact."""
    if not isinstance(query, str):
        raise TypeError(f"query must be a string, got {type(query).__name__}")
    cleaned = _ZERO_WIDTH_RE.sub("", query)
    cleaned = unicodedata.normalize("NFC", cleaned)
    return " ".join(cleaned.split())


def _dense_cosine(vec_a: Sequence[float], vec_b: Sequence[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for a, b in zip(vec_a, vec_b):
        dot += a * b
        norm_a += a * a
        norm_b += b * b
    if norm_a <= 0.0 or norm_b <= 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


def _sparse_dot(
    query_sparse: SparseEmbedding,
    cand_sparse: SparseEmbedding | Mapping[str, Any] | None,
) -> float:
    if not query_sparse.indices or cand_sparse is None:
        return 0.0

    if isinstance(cand_sparse, SparseEmbedding):
        cand_indices = cand_sparse.indices
        cand_values = cand_sparse.values
    else:
        cand_indices = cand_sparse.get("indices") or []
        cand_values = cand_sparse.get("values") or []

    if not cand_indices or not cand_values:
        return 0.0

    q_map = dict(zip(query_sparse.indices, query_sparse.values))
    score = 0.0
    for idx, val in zip(cand_indices, cand_values):
        q_val = q_map.get(int(idx))
        if q_val is not None:
            score += q_val * float(val)
    return score


def _timestamp_label(payload: Mapping[str, Any], turns: Sequence[TurnRecord]) -> str | None:
    start_ts = payload.get("start_timestamp")
    end_ts = payload.get("end_timestamp")
    if start_ts and end_ts:
        return str(start_ts) if start_ts == end_ts else f"{start_ts} - {end_ts}"
    if start_ts:
        return str(start_ts)

    start_time = payload.get("start_time")
    end_time = payload.get("end_time")
    if start_time is not None and end_time is not None:
        return f"{float(start_time):.2f}s - {float(end_time):.2f}s"
    if start_time is not None:
        return f"{float(start_time):.2f}s"

    date = payload.get("date") or (turns[0].date if turns else None)
    time = payload.get("time") or (turns[0].time if turns else None)
    parts = [p.strip() for p in (date, time) if isinstance(p, str) and p.strip()]
    return " ".join(parts) or None


def _base_confidence(memory_type: MemoryType) -> float:
    if memory_type == MemoryType.VERIFIED:
        return 1.0
    if memory_type == MemoryType.DERIVED:
        return 0.75
    if memory_type == MemoryType.UNCERTAIN:
        return 0.5
    return 0.0


class HybridRetriever:
    """Qdrant hybrid RRF retriever hydrated with full MongoDB turns and citations."""

    def __init__(
        self,
        mongo: MongoStore,
        qdrant: QdrantVectorStore,
        embedder: BaseEmbedder,
        reranker: Callable[[str, list[dict[str, Any]]], list[dict[str, Any]]] | None = None,
        min_dense_score: float = 0.25,
        min_sparse_score: float = 0.15,
        min_hybrid_score: float = 0.0,
        prefetch_limit: int = 20,
        relevant_dense_score: float = 0.0,
        relevant_sparse_score: float = 0.0,
        query_converter: Callable[[str], tuple[str | None, bool]] | None = None,
    ) -> None:
        self.mongo = mongo
        self.qdrant = qdrant
        self.embedder = embedder
        self.reranker = reranker
        self.min_dense_score = min_dense_score
        self.min_sparse_score = min_sparse_score
        self.min_hybrid_score = min_hybrid_score
        self.prefetch_limit = prefetch_limit
        self.relevant_dense_score = relevant_dense_score
        self.relevant_sparse_score = relevant_sparse_score
        self.query_converter = query_converter

    def _compute_underlying_similarities(
        self,
        query_dense: Sequence[float],
        query_sparse: SparseEmbedding,
        hit: Mapping[str, Any],
    ) -> tuple[float, float]:
        payload = hit.get("payload") or {}
        vec = hit.get("vector")
        dense_name = self.qdrant.dense_vector_name
        sparse_name = self.qdrant.sparse_vector_name

        cand_dense: Sequence[float] | None = None
        cand_sparse: SparseEmbedding | Mapping[str, Any] | None = None
        if isinstance(vec, Mapping):
            cand_dense = vec.get(dense_name)
            cand_sparse = vec.get(sparse_name)

        if cand_dense is None or cand_sparse is None:
            text = str(payload.get("text") or "")
            if text:
                re_encoded = self.embedder.encode_documents([text])[0]
                if cand_dense is None:
                    cand_dense = re_encoded.dense
                if cand_sparse is None:
                    cand_sparse = re_encoded.sparse

        dense_sim = _dense_cosine(query_dense, cand_dense) if cand_dense else 0.0
        sparse_sim = _sparse_dot(query_sparse, cand_sparse)
        return dense_sim, sparse_sim

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        filters: SearchFilters | Mapping[str, Any] | None = None,
    ) -> MemorySearchResponse:
        normalized_query = normalize_query(query)
        if not normalized_query:
            raise ValueError("Search query must not be empty or whitespace-only")

        normalized_mode = mode.strip().lower()
        if normalized_mode not in _VALID_MODES:
            raise ValueError(
                f"Unsupported retrieval mode {mode!r}; expected one of {sorted(_VALID_MODES)}"
            )

        parsed_filters: SearchFilters | None
        if filters is None:
            parsed_filters = None
        elif isinstance(filters, SearchFilters):
            parsed_filters = filters
        else:
            parsed_filters = SearchFilters.model_validate(dict(filters))

        if parsed_filters is not None and parsed_filters.memory_type == MemoryType.GENERATED:
            raise ValueError("Generated memories cannot be queried as factual memory")

        detected_language = detect_language(normalized_query)

        if top_k <= 0:
            return MemorySearchResponse(
                query=query,
                normalized_query=normalized_query,
                detected_language=detected_language,
                mode=normalized_mode,  # type: ignore[arg-type]
                total=0,
                results=[],
            )

        converted_query, keep_original = (
            self.query_converter(normalized_query) if self.query_converter else (None, False)
        )
        search_query = converted_query or normalized_query
        if converted_query and keep_original and normalized_mode == "hybrid":
            # One call for both: BGE-M3 has a fixed cost per call
            query_embeddings = self.embedder.encode_documents([search_query, normalized_query])
        else:
            query_embeddings = [self.embedder.encode_query(search_query)]
        q_emb = query_embeddings[0]

        raw_hits = self.qdrant.search(
            dense_vector=q_emb.dense,
            sparse_vector=q_emb.sparse,
            mode=normalized_mode,
            top_k=top_k,
            filters=parsed_filters,
            prefetch_limit=self.prefetch_limit,
            with_vectors=True,
            extra_queries=[(e.dense, e.sparse) for e in query_embeddings[1:]],
        )

        if self.reranker is not None and raw_hits:
            raw_hits = list(self.reranker(search_query, raw_hits))

        # Step 6: Mode-aware relevance & abstention filtering
        surviving: list[tuple[dict[str, Any], MemoryType, float]] = []
        relevant = False
        for hit in raw_hits:
            payload = hit.get("payload") or {}
            try:
                mem_type = normalize_memory_type(
                    payload.get("memory_type", MemoryType.VERIFIED.value)
                )
            except ValueError:
                continue
            if mem_type == MemoryType.GENERATED:
                continue

            score = float(hit.get("score", 0.0))
            if normalized_mode == "dense":
                if score < self.min_dense_score:
                    continue
                signal = score
                relevant = relevant or score >= self.relevant_dense_score
            elif normalized_mode in {"sparse", "keyword"}:
                if score < self.min_sparse_score:
                    continue
                signal = score
                relevant = relevant or score >= self.relevant_sparse_score
            else:
                if score < self.min_hybrid_score:
                    continue
                similarities = [
                    self._compute_underlying_similarities(e.dense, e.sparse, hit)
                    for e in query_embeddings
                ]
                dense_sim = max(dense for dense, _ in similarities)
                sparse_sim = max(sparse for _, sparse in similarities)
                if dense_sim < self.min_dense_score and sparse_sim < self.min_sparse_score:
                    continue
                signal = max(dense_sim, sparse_sim)
                relevant = (
                    relevant
                    or dense_sim >= self.relevant_dense_score
                    or sparse_sim >= self.relevant_sparse_score
                )

            surviving.append((hit, mem_type, signal))

        if not surviving:
            return MemorySearchResponse(
                query=query,
                normalized_query=normalized_query,
                detected_language=detected_language,
                mode=normalized_mode,  # type: ignore[arg-type]
                total=0,
                results=[],
                converted_query=converted_query,
                relevant=False,
            )

        # Step 7: Batch-fetch full TurnRecords from MongoDB for chunks & memories
        verified_only = bool(parsed_filters.verified_only) if parsed_filters else False
        all_segment_ids: list[str] = []
        seen_sids: set[str] = set()
        for hit, _, _ in surviving:
            payload = hit.get("payload") or {}
            for sid in payload.get("segment_ids") or []:
                if sid not in seen_sids:
                    seen_sids.add(sid)
                    all_segment_ids.append(sid)

        turns_by_id: dict[str, TurnRecord] = {}
        if all_segment_ids:
            segment_docs = self.mongo.get_segments_by_ids(
                all_segment_ids, verified_only=verified_only
            )
            for doc in segment_docs:
                turn = TurnRecord.model_validate(doc)
                turns_by_id[turn.segment_id] = turn

        # Step 8: Build MemoryCitation & calibrated MemorySearchResult objects
        results: list[MemorySearchResult] = []
        for hit, mem_type, signal in surviving:
            payload = hit.get("payload") or {}
            record_kind = str(payload.get("record_kind") or "chunk")
            hit_seg_ids = [str(sid) for sid in (payload.get("segment_ids") or [])]
            turns = [turns_by_id[sid] for sid in hit_seg_ids if sid in turns_by_id]

            if verified_only:
                if record_kind == "chunk" and not turns:
                    continue
                if record_kind == "memory" and hit_seg_ids and not turns:
                    continue
                if record_kind == "memory" and not hit_seg_ids and not payload.get("source_verified"):
                    continue

            conv_id = str(
                payload.get("conversation_id")
                or (turns[0].conversation_id if turns else "")
            )
            primary_seg_id = (
                hit_seg_ids[0]
                if hit_seg_ids
                else str(payload.get("memory_id") or payload.get("chunk_id") or hit.get("id"))
            )
            date = payload.get("date") or (turns[0].date if turns else None)
            time = payload.get("time") or (turns[0].time if turns else None)
            start_time = payload.get("start_time")
            end_time = payload.get("end_time")
            ts_label = _timestamp_label(payload, turns)

            citation = MemoryCitation(
                conversation_id=conv_id,
                segment_id=primary_seg_id,
                segment_ids=hit_seg_ids,
                start_time=start_time,
                end_time=end_time,
                date=date,
                time=time,
                timestamp_label=ts_label,
            )

            base_conf = _base_confidence(mem_type)
            if payload.get("confidence") is not None:
                try:
                    recorded_conf = max(0.0, min(1.0, float(payload["confidence"])))
                    base_conf = min(base_conf, recorded_conf)
                except (TypeError, ValueError):
                    pass
            clamped_signal = max(0.0, min(1.0, float(signal)))
            confidence = round(
                max(0.0, min(1.0, base_conf * (0.5 + 0.5 * clamped_signal))),
                4,
            )

            text = str(payload.get("text") or "")
            if not text and turns:
                text = "\n".join(f"{t.speaker}: {t.text_original}" for t in turns)

            results.append(
                MemorySearchResult(
                    chunk_id=str(payload.get("chunk_id") or hit.get("id")),
                    conversation_id=conv_id,
                    segment_id=primary_seg_id,
                    segment_ids=hit_seg_ids,
                    speakers=list(payload.get("speakers") or []),
                    language=str(payload.get("language") or "unknown"),
                    memory_type=mem_type,
                    confidence=confidence,
                    score=float(hit.get("score", 0.0)),
                    source_verified=bool(payload.get("source_verified", False)),
                    start_time=start_time,
                    end_time=end_time,
                    date=date,
                    time=time,
                    timestamp_label=ts_label,
                    citation=citation,
                    text=text,
                    turns=turns,
                )
            )

        return MemorySearchResponse(
            query=query,
            normalized_query=normalized_query,
            detected_language=detected_language,
            mode=normalized_mode,  # type: ignore[arg-type]
            total=len(results),
            results=results,
            converted_query=converted_query,
            relevant=relevant and bool(results),
        )
