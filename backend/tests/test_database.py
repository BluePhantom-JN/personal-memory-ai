"""Black-box acceptance tests for Phase 2 schemas, MongoDB adapter, and Qdrant store."""

from __future__ import annotations

import math

import pytest
from pydantic import ValidationError
from qdrant_client import models

from app.database.mongodb import InMemoryMongoStore, PyMongoStore, create_mongo_store
from app.database.qdrant import QdrantVectorStore
from app.schemas.memory import (
    ConversationChunk,
    ConversationRecord,
    MemoryRecord,
    MemoryType,
    PersonalityObservationRecord,
    SearchFilters,
    SegmentRecord,
    SparseEmbedding,
    normalize_memory_type,
)

DIM = 8


def _unit_vec(index: int, dim: int = DIM) -> list[float]:
    vec = [0.0] * dim
    vec[index] = 1.0
    return vec


def _make_chunk(
    chunk_id: str,
    conversation_id: str = "conv_001",
    segment_ids: list[str] | None = None,
    speakers: list[str] | None = None,
    language: str = "ta-en",
    source_verified: bool = True,
    source_type: str = "whatsapp",
    memory_type: MemoryType | str = MemoryType.VERIFIED,
    text: str = "mother: சாப்பிட்டாயா?",
) -> ConversationChunk:
    return ConversationChunk(
        chunk_id=chunk_id,
        conversation_id=conversation_id,
        segment_ids=segment_ids or ["seg_001", "seg_002", "seg_003"],
        speakers=speakers or ["mother", "son"],
        language=language,
        date="12/05/24",
        time="9:31 pm",
        start_timestamp="12/05/24 9:31 pm",
        end_timestamp="12/05/24 9:33 pm",
        mother_turns=2,
        turn_count=3,
        source_verified=source_verified,
        source_type=source_type,
        memory_type=memory_type,
        text=text,
    )


# ---------------------------------------------------------------------------
# 1. Schema & MemoryType validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("verified", MemoryType.VERIFIED),
        ("VERIFIED", MemoryType.VERIFIED),
        ("recorded", MemoryType.VERIFIED),
        (" recorded ", MemoryType.VERIFIED),
        ("derived", MemoryType.DERIVED),
        ("uncertain", MemoryType.UNCERTAIN),
        ("generated", MemoryType.GENERATED),
        (MemoryType.DERIVED, MemoryType.DERIVED),
    ],
)
def test_normalize_memory_type_valid(raw, expected):
    assert normalize_memory_type(raw) is expected


@pytest.mark.parametrize("bad_value", ["unknown", "", 123, "synthetic"])
def test_normalize_memory_type_rejects_invalid(bad_value):
    with pytest.raises(ValueError):
        normalize_memory_type(bad_value)


def test_schema_models_normalize_recorded_and_validate_bounds():
    conv = ConversationRecord(
        conversation_id="conv_wa_1",
        source_type="whatsapp",
        language="ta-en",
        speakers=["mother", "son"],
        message_count=4,
        verified=True,
        memory_type="recorded",
    )
    assert conv.memory_type is MemoryType.VERIFIED

    wa_seg = SegmentRecord(
        segment_id="seg_wa_1",
        conversation_id="conv_wa_1",
        speaker="mother",
        date="12/05/24",
        time="9:31 pm",
        text_original="சாப்பிட்டாயா?",
        language="ta",
        verified=True,
        memory_type="recorded",
    )
    assert wa_seg.memory_type is MemoryType.VERIFIED
    assert wa_seg.start is None and wa_seg.end is None

    audio_seg = SegmentRecord(
        segment_id="seg_au_1",
        conversation_id="conv_au_1",
        speaker="mother",
        start=1.5,
        end=4.2,
        text_original="Take care.",
        language="en",
        verified=True,
    )
    assert audio_seg.end == 4.2

    with pytest.raises(ValidationError):
        SegmentRecord(
            segment_id="seg_bad_equal",
            conversation_id="conv_au_1",
            speaker="mother",
            start=5.0,
            end=5.0,
            text_original="Bad bounds",
        )

    with pytest.raises(ValidationError):
        SegmentRecord(
            segment_id="seg_bad_rev",
            conversation_id="conv_au_1",
            speaker="mother",
            start=10.0,
            end=8.5,
            text_original="Bad bounds",
        )

    mem = MemoryRecord(
        memory_id="mem_1",
        category="advice",
        description="Stay calm before interviews.",
        memory_type="recorded",
    )
    assert mem.memory_type is MemoryType.VERIFIED

    flt = SearchFilters(memory_type="recorded")
    assert flt.memory_type is MemoryType.VERIFIED


def test_sparse_embedding_validation():
    valid = SparseEmbedding(indices=[1, 7, 42], values=[0.5, 1.2, 0.3])
    assert valid.indices == [1, 7, 42]

    empty = SparseEmbedding()
    assert empty.indices == [] and empty.values == []

    bad_cases = [
        {"indices": [1, 2], "values": [0.5]},  # length mismatch
        {"indices": [-1, 2], "values": [0.5, 0.5]},  # negative index
        {"indices": [5, 3], "values": [0.5, 0.5]},  # unsorted
        {"indices": [5, 5], "values": [0.5, 0.5]},  # duplicate index
        {"indices": [1], "values": [0.0]},  # zero value
        {"indices": [1], "values": [-0.2]},  # negative value
        {"indices": [1], "values": [math.nan]},  # NaN
        {"indices": [1], "values": [math.inf]},  # Inf
    ]
    for kwargs in bad_cases:
        with pytest.raises(ValidationError):
            SparseEmbedding(**kwargs)


# ---------------------------------------------------------------------------
# 2. InMemoryMongoStore & create_mongo_store
# ---------------------------------------------------------------------------


def test_create_mongo_store_factory_and_no_silent_fallback():
    mem_store = create_mongo_store("memory://", "mother_ai_test")
    assert isinstance(mem_store, InMemoryMongoStore)
    mem_store.close()

    pymongo_store = create_mongo_store(
        "mongodb://127.0.0.1:27017",
        "mother_ai_test",
        server_selection_timeout_ms=250,
    )
    assert isinstance(pymongo_store, PyMongoStore)
    assert not isinstance(pymongo_store, InMemoryMongoStore)
    pymongo_store.close()


def test_inmemory_mongo_upsert_idempotency_and_empty_noops():
    store = InMemoryMongoStore()
    store.ensure_indexes()

    assert store.upsert_conversations([]) == 0
    assert store.upsert_segments([]) == 0
    assert store.upsert_memories([]) == 0
    assert store.upsert_personality_observations([]) == 0
    assert store.get_segments_by_ids([]) == []

    conv = ConversationRecord(
        conversation_id="c1",
        source_type="whatsapp",
        language="ta",
        speakers=["mother", "son"],
        message_count=2,
        verified=True,
    )
    seg = SegmentRecord(
        segment_id="s1",
        conversation_id="c1",
        turn_index=0,
        speaker="mother",
        text_original="நலமா?",
        language="ta",
        verified=True,
    )
    mem = MemoryRecord(
        memory_id="m1",
        category="care",
        description="Checks on meals regularly.",
        source_conversation="c1",
        source_segments=["s1"],
        memory_type="recorded",
    )
    obs = PersonalityObservationRecord(
        observation_id="o1",
        pattern="Warm greeting first",
        evidence_conversations=["c1"],
        evidence_segments=["s1"],
    )

    assert store.upsert_conversations([conv]) == 1
    assert store.upsert_segments([seg]) == 1
    assert store.upsert_memories([mem]) == 1
    assert store.upsert_personality_observations([obs]) == 1

    # Re-upsert same IDs with updated fields -> counts must stay 1 each
    conv_updated = conv.model_copy(update={"message_count": 5})
    seg_updated = seg.model_copy(update={"text_normalized": "நலமா"})
    mem_updated = mem.model_copy(update={"description": "Updated care memory."})
    obs_updated = obs.model_copy(update={"confidence": 0.9})

    store.upsert_conversations([conv_updated])
    store.upsert_segments([seg_updated])
    store.upsert_memories([mem_updated])
    store.upsert_personality_observations([obs_updated])

    assert store.count_documents() == {
        "conversations": 1,
        "segments": 1,
        "memories": 1,
        "personality_observations": 1,
    }
    assert store.get_conversation("c1")["message_count"] == 5
    assert store.get_segments_by_ids(["s1"])[0]["text_normalized"] == "நலமா"
    assert store.list_memories()[0]["description"] == "Updated care memory."
    assert store.list_memories()[0]["memory_type"] == "verified"


def test_inmemory_mongo_filters_pagination_order_and_generated_exclusion():
    store = InMemoryMongoStore()
    store.upsert_conversations(
        [
            ConversationRecord(
                conversation_id="c_01",
                source_type="whatsapp",
                language="ta",
                speakers=["mother", "son"],
                verified=True,
            ),
            ConversationRecord(
                conversation_id="c_02",
                source_type="audio",
                language="en",
                speakers=["mother"],
                verified=True,
            ),
            ConversationRecord(
                conversation_id="c_03",
                source_type="whatsapp",
                language="ta-en",
                speakers=["mother", "son"],
                verified=False,
            ),
            ConversationRecord(
                conversation_id="c_04",
                source_type="whatsapp",
                language="ta",
                speakers=["son"],
                verified=True,
            ),
        ]
    )

    items, total = store.list_conversations(
        source_type="whatsapp", speaker="mother", verified=True
    )
    assert total == 1
    assert [c["conversation_id"] for c in items] == ["c_01"]

    items_ta, total_ta = store.list_conversations(language="ta", limit=1, offset=1)
    assert total_ta == 2
    assert [c["conversation_id"] for c in items_ta] == ["c_04"]

    store.upsert_segments(
        [
            SegmentRecord(
                segment_id="s_b",
                conversation_id="c_01",
                turn_index=1,
                speaker="son",
                text_original="Ok Amma",
                verified=False,
            ),
            SegmentRecord(
                segment_id="s_a",
                conversation_id="c_01",
                turn_index=0,
                speaker="mother",
                text_original="சாப்பிட்டாயா?",
                verified=True,
            ),
            SegmentRecord(
                segment_id="s_c",
                conversation_id="c_01",
                turn_index=2,
                speaker="mother",
                text_original="Take rest",
                verified=True,
            ),
        ]
    )

    # Order preservation & verified_only filter
    ordered = store.get_segments_by_ids(["s_c", "s_b", "s_a", "missing"])
    assert [s["segment_id"] for s in ordered] == ["s_c", "s_b", "s_a"]

    verified_ordered = store.get_segments_by_ids(
        ["s_c", "s_b", "s_a"], verified_only=True
    )
    assert [s["segment_id"] for s in verified_ordered] == ["s_c", "s_a"]

    conv_segs = store.get_segments_by_conversation("c_01", verified_only=True)
    assert [s["segment_id"] for s in conv_segs] == ["s_a", "s_c"]

    # Memory generated exclusion
    store.upsert_memories(
        [
            MemoryRecord(
                memory_id="m_ver",
                category="routine",
                description="Verified memory",
                memory_type=MemoryType.VERIFIED,
            ),
            MemoryRecord(
                memory_id="m_der",
                category="routine",
                description="Derived memory",
                memory_type=MemoryType.DERIVED,
            ),
            MemoryRecord(
                memory_id="m_gen",
                category="routine",
                description="AI generated draft",
                memory_type=MemoryType.GENERATED,
            ),
        ]
    )
    assert [m["memory_id"] for m in store.list_memories()] == ["m_der", "m_ver"]
    assert store.list_memories(memory_type=MemoryType.GENERATED, exclude_generated=True) == []
    assert [
        m["memory_id"]
        for m in store.list_memories(exclude_generated=False)
    ] == ["m_der", "m_gen", "m_ver"]


# ---------------------------------------------------------------------------
# 3. QdrantVectorStore (":memory:")
# ---------------------------------------------------------------------------


def test_qdrant_missing_collection_and_recreate():
    store = QdrantVectorStore(url=":memory:", collection_name="test_mem", dense_dim=DIM)
    assert store.search(_unit_vec(0), SparseEmbedding(indices=[1], values=[1.0])) == []

    chunk = _make_chunk("conv_1_chunk_0000")
    store.ensure_collection(recreate=False)
    store.upsert_chunks(
        [chunk],
        [_unit_vec(0)],
        [SparseEmbedding(indices=[10], values=[1.0])],
    )
    assert len(store.search(_unit_vec(0), mode="dense", top_k=5)) == 1

    store.ensure_collection(recreate=True)
    assert store.search(_unit_vec(0), mode="dense", top_k=5) == []
    store.close()


def test_qdrant_upsert_idempotency_and_generated_rejection():
    store = QdrantVectorStore(url=":memory:", collection_name="test_idemp", dense_dim=DIM)
    c1 = _make_chunk("conv_1_chunk_0000", text="First version")
    c1_v2 = _make_chunk("conv_1_chunk_0000", text="Updated version")
    sparse1 = SparseEmbedding(indices=[5], values=[1.0])

    assert store.upsert_chunks([], [], []) == 0
    assert store.upsert_memories([], [], []) == 0

    assert store.upsert_chunks([c1], [_unit_vec(0)], [sparse1]) == 1
    assert store.upsert_chunks([c1_v2], [_unit_vec(0)], [sparse1]) == 1

    mem1 = MemoryRecord(
        memory_id="mem_001",
        category="career",
        description="First memory text",
        source_conversation="conv_1",
        source_segments=["seg_001"],
        memory_type=MemoryType.VERIFIED,
    )
    mem1_v2 = mem1.model_copy(update={"description": "Updated memory text"})
    assert store.upsert_memories([mem1], [_unit_vec(1)], [sparse1]) == 1
    assert store.upsert_memories([mem1_v2], [_unit_vec(1)], [sparse1]) == 1

    info = store.client.get_collection("test_idemp")
    assert info.points_count == 2

    hits = store.search(_unit_vec(0), mode="dense", top_k=5)
    assert hits[0]["id"] == QdrantVectorStore.chunk_point_id("conv_1_chunk_0000")
    assert hits[0]["payload"]["text"] == "Updated version"

    mem_hits = store.search(_unit_vec(1), mode="dense", top_k=5)
    assert mem_hits[0]["id"] == QdrantVectorStore.memory_point_id("mem_001")
    assert mem_hits[0]["payload"]["text"] == "Updated memory text"
    assert mem_hits[0]["payload"]["record_kind"] == "memory"

    # Strict ValueError on generated chunks/memories/filters
    gen_chunk = _make_chunk("conv_1_chunk_gen", memory_type=MemoryType.GENERATED)
    with pytest.raises(ValueError, match="generated"):
        store.upsert_chunks([gen_chunk], [_unit_vec(2)], [sparse1])

    gen_mem = MemoryRecord(
        memory_id="mem_gen",
        category="test",
        description="Generated text",
        memory_type=MemoryType.GENERATED,
    )
    with pytest.raises(ValueError, match="generated"):
        store.upsert_memories([gen_mem], [_unit_vec(2)], [sparse1])

    with pytest.raises(ValueError, match="Generated"):
        store.search(_unit_vec(0), filters=SearchFilters(memory_type=MemoryType.GENERATED))

    store.close()


def test_qdrant_delete_conversation_chunks_preserves_memories():
    store = QdrantVectorStore(url=":memory:", collection_name="test_del", dense_dim=DIM)
    sparse = SparseEmbedding(indices=[1], values=[1.0])

    c_a = _make_chunk("conv_a_chunk_0000", conversation_id="conv_a")
    c_b = _make_chunk("conv_b_chunk_0000", conversation_id="conv_b")
    m_a = MemoryRecord(
        memory_id="mem_conv_a",
        category="advice",
        description="Memory anchored to conv_a",
        source_conversation="conv_a",
        source_segments=["seg_001"],
        memory_type=MemoryType.VERIFIED,
    )

    store.upsert_chunks([c_a, c_b], [_unit_vec(0), _unit_vec(0)], [sparse, sparse])
    store.upsert_memories([m_a], [_unit_vec(0)], [sparse])

    store.delete_conversation_chunks("conv_a")

    hits = store.search(_unit_vec(0), mode="dense", top_k=10)
    remaining_ids = {h["payload"]["chunk_id"] for h in hits}
    assert remaining_ids == {"conv_b_chunk_0000", "memory:mem_conv_a"}
    store.close()


def test_qdrant_search_modes_filters_must_not_and_empty_sparse_guard():
    store = QdrantVectorStore(url=":memory:", collection_name="test_search", dense_dim=DIM)

    c_ver = _make_chunk(
        "c_ver",
        conversation_id="conv_1",
        speakers=["mother", "son"],
        language="ta",
        source_verified=True,
        memory_type=MemoryType.VERIFIED,
        text="mother: சாப்பிட்டாயா?",
    )
    c_unc = _make_chunk(
        "c_unc",
        conversation_id="conv_2",
        speakers=["son"],
        language="en",
        source_verified=False,
        memory_type=MemoryType.UNCERTAIN,
        text="son: maybe around 6 pm",
    )

    store.upsert_chunks(
        [c_ver, c_unc],
        [_unit_vec(0), _unit_vec(1)],
        [
            SparseEmbedding(indices=[10, 20], values=[1.0, 0.5]),
            SparseEmbedding(indices=[30], values=[1.0]),
        ],
    )

    # Inject a rogue generated point directly into Qdrant to verify must_not defense-in-depth
    store.client.upsert(
        collection_name="test_search",
        points=[
            models.PointStruct(
                id=QdrantVectorStore.chunk_point_id("c_rogue_gen"),
                vector={
                    "dense": _unit_vec(0),
                    "sparse": models.SparseVector(indices=[10], values=[2.0]),
                },
                payload={
                    "record_kind": "chunk",
                    "chunk_id": "c_rogue_gen",
                    "conversation_id": "conv_1",
                    "segment_ids": ["seg_rogue"],
                    "speakers": ["mother"],
                    "language": "ta",
                    "memory_type": "generated",
                    "source_verified": True,
                    "source_type": "whatsapp",
                    "text": "Generated rogue text",
                },
            )
        ],
        wait=True,
    )

    # Hybrid (RRF) excludes rogue generated point and ranks c_ver first
    hybrid_hits = store.search(
        _unit_vec(0),
        SparseEmbedding(indices=[10], values=[1.0]),
        mode="hybrid",
        top_k=5,
    )
    hybrid_ids = [h["payload"]["chunk_id"] for h in hybrid_hits]
    assert "c_rogue_gen" not in hybrid_ids
    assert hybrid_ids[0] == "c_ver"

    # Even with matching language="ta" & verified_only=True, c_rogue_gen is blocked by must_not
    hybrid_filtered = store.search(
        _unit_vec(0),
        SparseEmbedding(indices=[10], values=[1.0]),
        mode="hybrid",
        top_k=5,
        filters=SearchFilters(language="ta", verified_only=True),
    )
    assert [h["payload"]["chunk_id"] for h in hybrid_filtered] == ["c_ver"]

    # Dense search with verified_only=True filters out c_unc and c_rogue_gen
    dense_hits = store.search(
        _unit_vec(1),
        mode="dense",
        top_k=5,
        filters=SearchFilters(verified_only=True),
    )
    assert all(h["payload"]["source_verified"] is True for h in dense_hits)
    assert [h["payload"]["chunk_id"] for h in dense_hits] == ["c_ver"]

    # Sparse & keyword alias
    sparse_hits = store.search(
        None,
        SparseEmbedding(indices=[30], values=[1.0]),
        mode="sparse",
        top_k=5,
    )
    keyword_hits = store.search(
        None,
        SparseEmbedding(indices=[30], values=[1.0]),
        mode="keyword",
        top_k=5,
    )
    assert [h["payload"]["chunk_id"] for h in sparse_hits] == ["c_unc"]
    assert [h["payload"]["chunk_id"] for h in keyword_hits] == ["c_unc"]

    # Empty sparse query guards
    assert store.search(None, SparseEmbedding(), mode="sparse") == []
    assert store.search(None, None, mode="keyword") == []

    # Hybrid with empty sparse falls back cleanly to dense
    hybrid_no_sparse = store.search(_unit_vec(0), SparseEmbedding(), mode="hybrid", top_k=5)
    no_sparse_ids = [h["payload"]["chunk_id"] for h in hybrid_no_sparse]
    assert "c_rogue_gen" not in no_sparse_ids
    assert no_sparse_ids[0] == "c_ver"

    store.close()


def test_qdrant_remote_url_does_not_fallback_to_memory():
    store = QdrantVectorStore(url="http://127.0.0.1:6333", collection_name="remote_chk", dense_dim=DIM)
    # In-memory QdrantClient has an attribute/location of ":memory:" whereas remote uses HTTP client
    assert store.url == "http://127.0.0.1:6333"
    assert store.client._client.__class__.__name__ != "QdrantLocal"
    store.close()
