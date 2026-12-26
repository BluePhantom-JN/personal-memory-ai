"""Black-box acceptance tests for Phase 3 chat endpoints & Phase 4 Phase 3 adapter."""

from __future__ import annotations

import io
import math
from pathlib import Path
import struct
import wave

from fastapi.testclient import TestClient
from pymongo.errors import ServerSelectionTimeoutError
import pytest

from app.api.deps import (
    get_chat_settings,
    get_llm_client,
    get_memory_manager,
    get_voice_chat_responder,
    get_voice_settings,
)
from app.core.config import Settings
from app.intelligence.chat_service import ChatService, Phase3VoiceChatResponder
from app.intelligence.llm import LocalFallbackLLMClient
from app.main import app
from app.memory.memory_manager import MemoryManager
from app.schemas.memory import ConversationRecord, MemoryType, SegmentRecord


def _make_wav_bytes(duration_sec: float = 0.5, sample_rate: int = 16000) -> bytes:
    n_frames = max(1, int(round(sample_rate * duration_sec)))
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        raw = bytearray()
        for idx in range(n_frames):
            val = int(12000 * math.sin(2.0 * math.pi * 210.0 * (idx / sample_rate)))
            raw.extend(struct.pack("<h", val))
        wf.writeframes(bytes(raw))
    return buf.getvalue()


def _seed_manager() -> MemoryManager:
    cfg = Settings(embedding_backend="local_fallback")
    manager = MemoryManager.from_settings(cfg, use_in_memory=True)
    convs = [
        ConversationRecord(
            conversation_id="conv_interview",
            source_file="synthetic_interview.txt",
            source_type="whatsapp",
            language="ta-en",
            date="2024-07-01",
            speakers=["mother", "son"],
            message_count=3,
            verified=True,
            memory_type=MemoryType.VERIFIED,
            topic="career",
        ),
    ]
    segs = [
        SegmentRecord(
            segment_id="seg_i1",
            conversation_id="conv_interview",
            turn_index=0,
            speaker="son",
            date="2024-07-01",
            time="6:00 pm",
            text_original="Amma tomorrow software interview இருக்கு.",
            language="ta-en",
            verified=True,
            memory_type=MemoryType.VERIFIED,
        ),
        SegmentRecord(
            segment_id="seg_i2",
            conversation_id="conv_interview",
            turn_index=1,
            speaker="mother",
            date="2024-07-01",
            time="6:01 pm",
            text_original="All the best, நல்லா prepare பண்ணி interview போ.",
            language="ta-en",
            verified=True,
            memory_type=MemoryType.VERIFIED,
        ),
        SegmentRecord(
            segment_id="seg_i3",
            conversation_id="conv_interview",
            turn_index=2,
            speaker="son",
            date="2024-07-01",
            time="6:02 pm",
            text_original="Thanks amma, morning call பண்றேன்.",
            language="ta-en",
            verified=True,
            memory_type=MemoryType.VERIFIED,
        ),
    ]
    manager.ingest_dataset(convs, segs, show_progress=False)
    return manager


@pytest.fixture()
def chat_client():
    manager = _seed_manager()
    cfg = Settings(
        embedding_backend="local_fallback",
        llm_provider="local_fallback",
    )
    app.dependency_overrides[get_memory_manager] = lambda: manager
    app.dependency_overrides[get_chat_settings] = lambda: cfg
    app.dependency_overrides[get_llm_client] = lambda: LocalFallbackLLMClient()
    try:
        with TestClient(app) as client:
            yield client, manager
    finally:
        app.dependency_overrides.clear()
        manager.close()


def test_post_chat_and_sources_roundtrip_and_abstention(chat_client):
    client, manager = chat_client

    # Grounded Tamil-English query
    resp = client.post(
        "/api/v1/chat",
        json={
            "message": "Tomorrow software interview பற்றி அம்மா என்ன சொன்னாங்க?",
            "session_id": "sess_alpha",
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["session_id"] == "sess_alpha"
    assert body["used_rag"] is True
    assert body["grounded"] is True
    assert body["abstained"] is False
    assert body["memory_type"] == "generated"
    assert body["ai_generated"] is True
    assert body["ai_generated_label"] == "AI-generated"
    assert body["detected_language"] == "ta-en"
    assert any(src["conversation_id"] == "conv_interview" for src in body["sources"])
    assert manager.mongo.count_chat_history() == 1

    # Inspect stored original sources
    src_resp = client.get(f"/api/v1/chat/{body['chat_id']}/sources")
    assert src_resp.status_code == 200
    src_body = src_resp.json()
    assert src_body["chat_id"] == body["chat_id"]
    assert src_body["memory_type"] == "generated"
    assert src_body["ai_generated"] is True
    assert len(src_body["sources"]) == len(body["sources"])

    # Unanswerable query abstains cleanly
    unans_resp = client.post(
        "/api/v1/chat",
        json={
            "message": "Did we discuss building a submarine on Mars?",
            "session_id": "sess_alpha",
        },
    )
    assert unans_resp.status_code == 200
    unans_body = unans_resp.json()
    assert unans_body["abstained"] is True
    assert unans_body["sources"] == []
    assert "could not find" in unans_body["reply"].lower()

    # Experiment 1 mode (use_rag=False)
    exp1_resp = client.post(
        "/api/v1/chat",
        json={
            "message": "What did we discuss about the software interview?",
            "use_rag": False,
        },
    )
    assert exp1_resp.status_code == 200
    assert exp1_resp.json()["used_rag"] is False
    assert exp1_resp.json()["sources"] == []


def test_chat_api_error_codes_400_404_422_503(chat_client):
    client, _ = chat_client

    # 422 whitespace-only message
    r_blank = client.post("/api/v1/chat", json={"message": "   "})
    assert r_blank.status_code == 422

    # 400 requesting memory_type="generated" in RAG filter
    r_gen = client.post(
        "/api/v1/chat",
        json={"message": "interview", "filters": {"memory_type": "generated"}},
    )
    assert r_gen.status_code == 400

    # 404 unknown chat_id
    r_404 = client.get("/api/v1/chat/chat_does_not_exist/sources")
    assert r_404.status_code == 404

    # 400 invalid chat_id characters
    r_bad_id = client.get("/api/v1/chat/bad.id!$/sources")
    assert r_bad_id.status_code == 400

    # 400 invalid LLM provider
    app.dependency_overrides[get_chat_settings] = lambda: Settings(
        llm_provider="bogus_provider"
    )
    app.dependency_overrides.pop(get_llm_client, None)
    r_bad_llm = client.post("/api/v1/chat", json={"message": "interview"})
    assert r_bad_llm.status_code == 400

    # 503 remote LLM unavailable (missing base URL)
    app.dependency_overrides[get_chat_settings] = lambda: Settings(
        llm_provider="colab_http",
        llm_base_url=None,
        llm_model="qwen2.5:7b",
    )
    r_503_llm = client.post("/api/v1/chat", json={"message": "interview"})
    assert r_503_llm.status_code == 503

    # 503 DB unavailable on GET /chat/{id}/sources
    class _OfflineMongo:
        def get_chat_record(self, _chat_id: str):
            raise ServerSelectionTimeoutError("MongoDB offline")

    class _OfflineManager:
        mongo = _OfflineMongo()

    app.dependency_overrides[get_memory_manager] = lambda: _OfflineManager()
    app.dependency_overrides[get_llm_client] = lambda: LocalFallbackLLMClient()
    r_503_db = client.get("/api/v1/chat/chat_abc123/sources")
    assert r_503_db.status_code == 503


def test_voice_chat_routes_through_phase3_responder_when_wired(tmp_path: Path):
    manager = _seed_manager()
    service = ChatService(manager, LocalFallbackLLMClient())
    voice_cfg = Settings(
        voice_output_dir=tmp_path / "voice_outputs",
        voice_asr_backend="local_fallback",
        voice_tts_backend="local_fallback",
        voice_chat_responder="phase3",
    )
    app.dependency_overrides[get_voice_settings] = lambda: voice_cfg
    app.dependency_overrides[get_voice_chat_responder] = lambda: Phase3VoiceChatResponder(
        service
    )
    try:
        with TestClient(app) as client:
            resp = client.post(
                "/api/v1/chat/voice",
                files={"audio": ("query.wav", _make_wav_bytes(), "audio/wav")},
            )
            assert resp.status_code == 200
            body = resp.json()
            assert body["responder_mode"] == "phase3_rag_llm"
            assert body["memory_type"] == "generated"
            assert body["ai_generated"] is True
            assert body["ai_generated_label"] == "AI-generated"
    finally:
        app.dependency_overrides.clear()
        manager.close()
