"""Black-box acceptance tests for Phase 2 chunking, embeddings, retrieval, manager, and loader."""

from __future__ import annotations

import builtins
import importlib.util
import json
import math
from pathlib import Path
import sys
import types

import pytest

from app.core.config import Settings
from app.memory.chunking import chunk_conversation_segments
from app.memory.embeddings import (
    BGEM3Embedder,
    LocalMultilingualEmbedder,
    create_embedder,
)
from app.memory.loader import load_curated_dataset, load_into_manager
from app.memory.memory_manager import MemoryManager
from app.schemas.memory import (
    ConversationRecord,
    MemoryRecord,
    MemoryType,
    SearchFilters,
    SegmentRecord,
)


def _wa_seg(
    seg_id: str,
    speaker: str,
    text: str,
    *,
    conv_id: str = "conv_wa",
    turn_index: int | None = None,
    date: str | None = "12/05/24",
    time: str | None = "9:30 pm",
    language: str = "ta-en",
    verified: bool = True,
    memory_type: MemoryType | str | None = None,
) -> SegmentRecord:
    return SegmentRecord(
        segment_id=seg_id,
        conversation_id=conv_id,
        turn_index=turn_index,
        source_type="whatsapp",
        speaker=speaker,
        date=date,
        time=time,
        text_original=text,
        language=language,
        verified=verified,
        memory_type=memory_type,
    )


def _audio_seg(
    seg_id: str,
    speaker: str,
    start: float,
    end: float,
    text: str,
    *,
    conv_id: str = "conv_au",
    turn_index: int | None = None,
    language: str = "en",
    verified: bool = True,
) -> SegmentRecord:
    return SegmentRecord(
        segment_id=seg_id,
        conversation_id=conv_id,
        turn_index=turn_index,
        source_type="audio",
        speaker=speaker,
        start=start,
        end=end,
        text_original=text,
        language=language,
        verified=verified,
    )


# ---------------------------------------------------------------------------
# 1. chunking.py
# ---------------------------------------------------------------------------


def test_chunking_sliding_window_bounds_and_clean_termination():
    segs = [
        _wa_seg(f"s_{i:02d}", "mother" if i % 2 == 0 else "son", f"Turn {i}", turn_index=i)
        for i in range(12)
    ]
    chunks = chunk_conversation_segments(segs, min_turns=3, max_turns=8, overlap_turns=2)
    assert len(chunks) >= 2
    for c in chunks:
        assert 3 <= c.turn_count <= 8
        assert len(c.segment_ids) == c.turn_count

    # Verify overlap between consecutive chunks and no trailing subset duplicate
    assert chunks[-1].segment_ids[-1] == "s_11"
    overlap = set(chunks[0].segment_ids) & set(chunks[1].segment_ids)
    assert 1 <= len(overlap) <= 2

    # Exact max_turns=8 conversation terminates cleanly in 1 chunk
    exact_8 = chunk_conversation_segments(segs[:8], min_turns=3, max_turns=8, overlap_turns=2)
    assert len(exact_8) == 1
    assert exact_8[0].turn_count == 8


def test_chunking_short_conversation_preserved():
    for count in (1, 2):
        segs = [
            _wa_seg(f"s_{i}", "mother", "சாப்பிட்டாயா?", turn_index=i, language="ta")
            for i in range(count)
        ]
        chunks = chunk_conversation_segments(segs, min_turns=3, max_turns=8, overlap_turns=2)
        assert len(chunks) == 1
        assert chunks[0].turn_count == count
        assert chunks[0].segment_ids == [f"s_{i}" for i in range(count)]


def test_chunking_qa_question_extension_within_max_turns():
    # With max_turns=6, target_turns=5. Turn index 4 ends with '?' so window extends to 6 to include answer at index 5.
    segs = [
        _wa_seg("s_0", "mother", "Morning", turn_index=0),
        _wa_seg("s_1", "son", "Good morning", turn_index=1),
        _wa_seg("s_2", "mother", "Reached office?", turn_index=2),
        _wa_seg("s_3", "son", "Yes just reached", turn_index=3),
        _wa_seg("s_4", "mother", "Did you have breakfast?", turn_index=4),
        _wa_seg("s_5", "son", "Yes ate idli and coffee", turn_index=5),
        _wa_seg("s_6", "mother", "Good take care", turn_index=6),
        _wa_seg("s_7", "son", "Ok Amma", turn_index=7),
        _wa_seg("s_8", "mother", "Call evening", turn_index=8),
    ]
    chunks = chunk_conversation_segments(segs, min_turns=3, max_turns=6, overlap_turns=2)
    assert chunks[0].segment_ids == ["s_0", "s_1", "s_2", "s_3", "s_4", "s_5"]
    assert chunks[0].turn_count == 6


def test_chunking_session_splits_no_backward_overlap():
    # WhatsApp date change between turn 3 and turn 4
    wa_segs = [
        _wa_seg("w_0", "mother", "Turn 0", turn_index=0, date="12/05/24"),
        _wa_seg("w_1", "son", "Turn 1", turn_index=1, date="12/05/24"),
        _wa_seg("w_2", "mother", "Turn 2", turn_index=2, date="12/05/24"),
        _wa_seg("w_3", "son", "Turn 3", turn_index=3, date="12/05/24"),
        _wa_seg("w_4", "mother", "Next day 4", turn_index=4, date="13/05/24"),
        _wa_seg("w_5", "son", "Next day 5", turn_index=5, date="13/05/24"),
        _wa_seg("w_6", "mother", "Next day 6", turn_index=6, date="13/05/24"),
    ]
    wa_chunks = chunk_conversation_segments(wa_segs, min_turns=3, max_turns=8, overlap_turns=2)
    assert len(wa_chunks) == 2
    assert wa_chunks[0].segment_ids == ["w_0", "w_1", "w_2", "w_3"]
    assert wa_chunks[1].segment_ids == ["w_4", "w_5", "w_6"]

    # Audio >300s gap between turn 2 (ends 30.0s) and turn 3 (starts 400.0s)
    au_segs = [
        _audio_seg("a_0", "mother", 0.0, 5.0, "Hello", turn_index=0),
        _audio_seg("a_1", "son", 6.0, 12.0, "Hi Amma", turn_index=1),
        _audio_seg("a_2", "mother", 13.0, 30.0, "Talk later", turn_index=2),
        _audio_seg("a_3", "mother", 400.0, 410.0, "Back now", turn_index=3),
        _audio_seg("a_4", "son", 411.0, 420.0, "Yes listening", turn_index=4),
        _audio_seg("a_5", "mother", 421.0, 430.0, "Take care", turn_index=5),
    ]
    au_chunks = chunk_conversation_segments(au_segs, min_turns=3, max_turns=8, overlap_turns=2)
    assert len(au_chunks) == 2
    assert au_chunks[0].segment_ids == ["a_0", "a_1", "a_2"]
    assert au_chunks[1].segment_ids == ["a_3", "a_4", "a_5"]
    assert au_chunks[0].start_timestamp == "0.00s"
    assert au_chunks[0].end_timestamp == "30.00s"


def test_chunking_timestamp_without_none_and_skips_generated():
    segs = [
        _wa_seg("s_0", "mother", "சாப்பிட்டாயா?", turn_index=0, date="12/05/24", time=None),
        _wa_seg("s_1", "son", "AI draft", turn_index=1, memory_type=MemoryType.GENERATED),
        _wa_seg("s_2", "son", "Yes Amma", turn_index=2, date="12/05/24", time=None),
        _wa_seg("s_3", "mother", "Good", turn_index=3, date="12/05/24", time=None),
    ]
    chunks = chunk_conversation_segments(segs, min_turns=3, max_turns=8, overlap_turns=2)
    assert len(chunks) == 1
    assert "s_1" not in chunks[0].segment_ids
    assert chunks[0].start_timestamp == "12/05/24"
    assert chunks[0].end_timestamp == "12/05/24"
    assert "None" not in (chunks[0].start_timestamp or "")

    gen_conv = ConversationRecord(
        conversation_id="conv_wa",
        memory_type=MemoryType.GENERATED,
    )
    assert chunk_conversation_segments(segs, conversation=gen_conv) == []


# ---------------------------------------------------------------------------
# 2. embeddings.py
# ---------------------------------------------------------------------------


def test_local_multilingual_embedder_vectors_zero_norm_and_sparse_uniqueness():
    embedder = LocalMultilingualEmbedder(dense_dim=1024)
    samples = [
        "சாப்பிட்டாயா? மதிய உணவு நல்லா சாப்பிடு",
        "Did you eat lunch properly today?",
        "இன்று interview எப்படி போச்சு? Don't worry.",
    ]
    outputs = embedder.encode_documents(samples)
    assert len(outputs) == 3

    for out in outputs:
        assert len(out.dense) == 1024
        assert all(math.isfinite(x) for x in out.dense)
        norm = math.sqrt(sum(x * x for x in out.dense))
        assert norm == pytest.approx(1.0, abs=1e-5)

        # Strict ascending unique indices and positive finite values
        indices = out.sparse.indices
        assert indices == sorted(set(indices))
        assert all(idx >= 1 for idx in indices)
        assert all(math.isfinite(v) and v > 0.0 for v in out.sparse.values)

    # Zero-norm guard on empty and punctuation-only inputs
    for blank in ("", "   ", "!!! ??? ..."):
        out = embedder.encode_query(blank)
        assert len(out.dense) == 1024
        assert all(x == 0.0 and math.isfinite(x) for x in out.dense)
        assert out.sparse.indices == []
        assert out.sparse.values == []

    # Determinism
    assert embedder.encode_query(samples[2]) == outputs[2]


def test_create_embedder_auto_fallback_and_bgem3_lazy_import(monkeypatch):
    # When FlagEmbedding is absent, auto returns LocalMultilingualEmbedder
    monkeypatch.setattr(importlib.util, "find_spec", lambda name: None)
    auto_emb = create_embedder("auto", dense_dim=1024)
    assert isinstance(auto_emb, LocalMultilingualEmbedder)

    # Constructing BGEM3Embedder must NOT import FlagEmbedding prematurely
    monkeypatch.delitem(sys.modules, "FlagEmbedding", raising=False)
    real_import = builtins.__import__

    def _forbid_flag(name, *args, **kwargs):
        if name == "FlagEmbedding":
            raise AssertionError("FlagEmbedding imported eagerly during __init__")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", _forbid_flag)
    bge = BGEM3Embedder(dense_dim=8)
    assert bge._model is None

    # Now restore import and provide a lightweight fake FlagEmbedding module to test lazy encode
    monkeypatch.setattr(builtins, "__import__", real_import)

    class _FakeModel:
        def __init__(self, model_name, use_fp16=False):
            self.model_name = model_name
            self.use_fp16 = use_fp16

        def encode(self, texts, **kwargs):
            return {
                "dense_vecs": [[1.0] + [0.0] * 7 for _ in texts],
                "lexical_weights": [{"hello": 0.8, "world": 0.4, "bad": -1.0} for _ in texts],
            }

    fake_mod = types.ModuleType("FlagEmbedding")
    fake_mod.BGEM3FlagModel = _FakeModel
    monkeypatch.setitem(sys.modules, "FlagEmbedding", fake_mod)

    res = bge.encode_query("hello world")
    assert len(res.dense) == 8
    assert res.dense[0] == pytest.approx(1.0)
    assert len(res.sparse.indices) == 2
    assert res.sparse.indices == sorted(set(res.sparse.indices))


def test_bge_m3_sends_many_batches_per_call_and_keeps_order():
    """FlagEmbedding repeats the first batch of each call, so one call per batch doubles the work."""
    calls: list[tuple[int, int]] = []

    class _FakeModel:
        def encode(self, texts, batch_size, **kwargs):
            calls.append((len(texts), batch_size))
            return {
                "dense_vecs": [[1.0, float(text)] for text in texts],
                "lexical_weights": [{} for _ in texts],
            }

    bge = BGEM3Embedder(dense_dim=2, batch_size=16)
    bge._model = _FakeModel()

    results = bge.encode_documents([str(i) for i in range(300)])

    assert calls == [(256, 16), (44, 16)]
    assert [round(r.dense[1] / r.dense[0]) for r in results] == list(range(300))


# ---------------------------------------------------------------------------
# 3. retrieval.py & memory_manager.py
# ---------------------------------------------------------------------------


def _build_in_memory_manager() -> MemoryManager:
    cfg = Settings(
        embedding_backend="local_fallback",
        embedding_dense_dim=1024,
        retrieval_min_dense_score=0.15,
        retrieval_min_sparse_score=0.10,
        retrieval_min_hybrid_score=0.0,
    )
    return MemoryManager.from_settings(cfg, use_in_memory=True)


def test_memory_manager_end_to_end_citations_modes_and_generated_guard():
    mgr = _build_in_memory_manager()
    try:
        convs = [
            ConversationRecord(
                conversation_id="conv_01",
                source_type="whatsapp",
                language="ta-en",
                speakers=["mother", "son"],
                message_count=3,
                verified=True,
                topic="interview",
            ),
            ConversationRecord(
                conversation_id="conv_02",
                source_type="whatsapp",
                language="en",
                speakers=["son"],
                message_count=1,
                verified=False,
                topic="unverified",
            ),
        ]
        segs = [
            _wa_seg(
                "seg_01",
                "mother",
                "இன்று interview எப்படி போச்சு?",
                conv_id="conv_01",
                turn_index=0,
                language="ta-en",
                verified=True,
            ),
            _wa_seg(
                "seg_02",
                "son",
                "It went well Amma, technical interview round finished.",
                conv_id="conv_01",
                turn_index=1,
                language="en",
                verified=True,
            ),
            _wa_seg(
                "seg_03",
                "mother",
                "சந்தோஷம், நல்லா rest எடு.",
                conv_id="conv_01",
                turn_index=2,
                language="ta-en",
                verified=True,
            ),
            _wa_seg(
                "seg_unver",
                "son",
                "Unverified note about interview schedule.",
                conv_id="conv_02",
                turn_index=0,
                language="en",
                verified=False,
            ),
        ]
        mems = [
            MemoryRecord(
                memory_id="mem_derived",
                category="career",
                description="Discusses technical interview progress calmly.",
                people=["mother", "son"],
                source_conversation="conv_01",
                source_segments=["seg_01", "seg_02"],
                memory_type=MemoryType.DERIVED,
                confidence=0.85,
                language="ta-en",
                date="12/05/24",
            ),
            MemoryRecord(
                memory_id="mem_uncertain",
                category="schedule",
                description="Uncertain note about travel ticket timing.",
                people=["son"],
                source_conversation="conv_02",
                source_segments=["seg_unver"],
                memory_type=MemoryType.UNCERTAIN,
                confidence=0.6,
                language="en",
                date="12/05/24",
            ),
            MemoryRecord(
                memory_id="mem_generated",
                category="draft",
                description="Generated AI reply about interview",
                memory_type=MemoryType.GENERATED,
            ),
        ]

        counts = mgr.ingest_dataset(convs, segs, mems)
        assert counts["conversations"] == 2
        assert counts["segments"] == 4
        assert counts["memories"] == 3
        assert counts["chunks_indexed"] == 2
        assert counts["memories_indexed"] == 2  # generated excluded

        # Also check record_memory never indexes generated
        mgr.record_memory(
            MemoryRecord(
                memory_id="mem_gen_2",
                category="draft",
                description="Another generated AI reply",
                memory_type=MemoryType.GENERATED,
            )
        )

        # Search across hybrid, dense, keyword modes with exact citations & full TurnRecords
        for mode in ("hybrid", "dense", "keyword"):
            resp = mgr.search_memories("technical interview", top_k=5, mode=mode)
            assert resp.total >= 1
            top = resp.results[0]
            assert top.citation.conversation_id == top.conversation_id
            assert top.citation.segment_id == top.segment_id
            assert top.citation.timestamp_label is not None
            assert len(top.turns) >= 1
            assert all(r.memory_type != MemoryType.GENERATED for r in resp.results)

        # Filter by DERIVED and verify source_segments hydrated from MongoDB
        derived_resp = mgr.search_memories(
            "technical interview progress",
            mode="hybrid",
            filters=SearchFilters(memory_type=MemoryType.DERIVED),
        )
        assert derived_resp.total >= 1
        assert derived_resp.results[0].memory_type == MemoryType.DERIVED
        assert [t.segment_id for t in derived_resp.results[0].turns] == ["seg_01", "seg_02"]

        # Filter by UNCERTAIN
        unc_resp = mgr.search_memories(
            "travel ticket timing",
            mode="hybrid",
            filters=SearchFilters(memory_type=MemoryType.UNCERTAIN),
        )
        assert unc_resp.total >= 1
        assert unc_resp.results[0].memory_type == MemoryType.UNCERTAIN

        # verified_only=True drops unverified hits
        ver_resp = mgr.search_memories(
            "interview",
            mode="hybrid",
            filters=SearchFilters(verified_only=True),
        )
        assert ver_resp.total >= 1
        assert all(r.source_verified is True for r in ver_resp.results)
        assert all(r.conversation_id != "conv_02" for r in ver_resp.results)

        # Reject generated query filter and blank queries
        with pytest.raises(ValueError):
            mgr.search_memories("interview", filters=SearchFilters(memory_type=MemoryType.GENERATED))
        with pytest.raises(ValueError):
            mgr.search_memories("   ")

        # Unanswerable query abstains cleanly
        abstain = mgr.search_memories("quantum chromodynamics supernova lattice", mode="hybrid")
        assert abstain.results == []
        assert abstain.total == 0
    finally:
        mgr.close()


def test_index_conversation_reindexing_deletes_stale_chunks_preserves_memories():
    mgr = _build_in_memory_manager()
    try:
        conv = ConversationRecord(
            conversation_id="conv_reindex",
            source_type="whatsapp",
            language="en",
            speakers=["mother", "son"],
            verified=True,
        )
        old_segs = [
            _wa_seg("old_1", "mother", "Remember blue umbrella", conv_id="conv_reindex", turn_index=0, language="en"),
            _wa_seg("old_2", "son", "Yes blue umbrella", conv_id="conv_reindex", turn_index=1, language="en"),
        ]
        mem = MemoryRecord(
            memory_id="mem_keep",
            category="routine",
            description="Mother reminds about monsoon preparation",
            source_conversation="conv_reindex",
            source_segments=["old_1"],
            memory_type=MemoryType.VERIFIED,
            language="en",
        )
        mgr.ingest_dataset([conv], old_segs, [mem])

        # Replace segments with new topic and re-index conversation
        new_segs = [
            _wa_seg("new_1", "mother", "Did you pack warm sweater", conv_id="conv_reindex", turn_index=0, language="en"),
            _wa_seg("new_2", "son", "Yes packed warm sweater", conv_id="conv_reindex", turn_index=1, language="en"),
        ]
        mgr.mongo.upsert_segments(new_segs)
        indexed = mgr.index_conversation("conv_reindex", conversation=conv, segments=new_segs)
        assert indexed == 1

        # Old chunk keyword must no longer match; new chunk and preserved memory must match
        old_hits = mgr.search_memories("umbrella", mode="keyword")
        assert all("Remember blue umbrella" not in r.text for r in old_hits.results)

        new_hits = mgr.search_memories("warm sweater", mode="keyword")
        assert len(new_hits.results) >= 1

        mem_hits = mgr.search_memories("monsoon preparation", mode="keyword")
        assert any(r.chunk_id == "memory:mem_keep" for r in mem_hits.results)
    finally:
        mgr.close()


# ---------------------------------------------------------------------------
# 4. loader.py
# ---------------------------------------------------------------------------


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )


def test_loader_ingests_synthetic_jsonl_and_handles_missing_files(tmp_path: Path):
    # Only whatsapp_segments.jsonl present (conversations, memories, observations missing)
    _write_jsonl(
        tmp_path / "whatsapp_segments.jsonl",
        [
            {
                "segment_id": "wa_s1",
                "conversation_id": "wa_c1",
                "source_file": "chat.txt",
                "source_type": "whatsapp",
                "speaker": "mother",
                "date": "12/05/24",
                "time": "9:31 pm",
                "text_original": "சாப்பிட்டாயா?",
                "language": "ta",
                "verified": True,
            },
            {
                "segment_id": "wa_s2",
                "conversation_id": "wa_c1",
                "source_file": "chat.txt",
                "source_type": "whatsapp",
                "speaker": "son",
                "date": "12/05/24",
                "time": "9:32 pm",
                "text_original": "Yes Amma, had dosa.",
                "language": "en",
                "verified": True,
            },
        ],
    )

    convs, segs, mems, obs = load_curated_dataset(tmp_path)
    assert len(convs) == 1  # Synthesized from segments
    assert convs[0]["conversation_id"] == "wa_c1"
    assert convs[0]["language"] == "ta-en"
    assert convs[0]["verified"] is True
    assert [s["turn_index"] for s in segs] == [0, 1]
    assert mems == []
    assert obs == []

    # Add optional conversations, memories, and observations JSONL and load into MemoryManager
    _write_jsonl(
        tmp_path / "whatsapp_conversations.jsonl",
        [
            {
                "conversation_id": "wa_c1",
                "source_file": "chat.txt",
                "source_type": "whatsapp",
                "language": "ta-en",
                "speakers": ["mother", "son"],
                "message_count": 2,
                "verified": True,
            }
        ],
    )
    _write_jsonl(
        tmp_path / "memories.jsonl",
        [
            {
                "memory_id": "m_load_1",
                "category": "food",
                "description": "Son had dosa for dinner.",
                "source_conversation": "wa_c1",
                "source_segments": ["wa_s1", "wa_s2"],
                "memory_type": "recorded",
            }
        ],
    )
    _write_jsonl(
        tmp_path / "personality_observations.jsonl",
        [
            {
                "observation_id": "obs_1",
                "pattern": "Asks about meals warmly",
                "evidence_conversations": ["wa_c1"],
                "evidence_segments": ["wa_s1"],
            }
        ],
    )

    mgr = _build_in_memory_manager()
    try:
        counts = load_into_manager(tmp_path, mgr, recreate_collection=True)
        assert counts == {
            "conversations": 1,
            "segments": 2,
            "memories": 1,
            "personality_observations": 1,
            "chunks_indexed": 1,
            "memories_indexed": 1,
        }
        resp = mgr.search_memories("dosa dinner", mode="hybrid")
        assert resp.total >= 1
        assert resp.results[0].citation.conversation_id == "wa_c1"
    finally:
        mgr.close()
