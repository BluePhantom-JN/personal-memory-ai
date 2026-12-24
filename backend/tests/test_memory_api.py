"""Black-box acceptance tests for Phase 2 FastAPI memory & conversation endpoints."""

from __future__ import annotations

from fastapi.testclient import TestClient
import httpx
from pymongo.errors import PyMongoError
import pytest

from app.api.deps import get_memory_manager
from app.core.config import Settings
from app.main import app
from app.memory.memory_manager import MemoryManager
from app.schemas.memory import ConversationRecord, MemoryRecord, MemoryType, SegmentRecord


def _seed_manager() -> MemoryManager:
    cfg = Settings(
        embedding_backend="local_fallback",
        embedding_dense_dim=1024,
        retrieval_min_dense_score=0.15,
        retrieval_min_sparse_score=0.10,
        retrieval_min_hybrid_score=0.0,
    )
    mgr = MemoryManager.from_settings(cfg, use_in_memory=True)
    convs = [
        ConversationRecord(
            conversation_id="conv_wa_taen",
            source_type="whatsapp",
            language="ta-en",
            speakers=["mother", "son"],
            message_count=3,
            verified=True,
            topic="interview",
        ),
        ConversationRecord(
            conversation_id="conv_au_en",
            source_type="audio",
            language="en",
            speakers=["mother", "son"],
            message_count=2,
            verified=True,
            topic="health",
        ),
        ConversationRecord(
            conversation_id="conv_wa_unver",
            source_type="whatsapp",
            language="ta",
            speakers=["son"],
            message_count=1,
            verified=False,
            topic="draft",
        ),
    ]
    segs = [
        SegmentRecord(
            segment_id="seg_w1",
            conversation_id="conv_wa_taen",
            turn_index=0,
            source_type="whatsapp",
            speaker="mother",
            date="12/05/24",
            time="9:30 pm",
            text_original="இன்று interview எப்படி போச்சு?",
            language="ta-en",
            verified=True,
        ),
        SegmentRecord(
            segment_id="seg_w2",
            conversation_id="conv_wa_taen",
            turn_index=1,
            source_type="whatsapp",
            speaker="son",
            date="12/05/24",
            time="9:31 pm",
            text_original="Technical interview round went very well Amma.",
            language="en",
            verified=True,
        ),
        SegmentRecord(
            segment_id="seg_w3",
            conversation_id="conv_wa_taen",
            turn_index=2,
            source_type="whatsapp",
            speaker="mother",
            date="12/05/24",
            time="9:32 pm",
            text_original="நல்லா rest எடு.",
            language="ta-en",
            verified=True,
        ),
        SegmentRecord(
            segment_id="seg_a1",
            conversation_id="conv_au_en",
            turn_index=0,
            source_type="audio",
            speaker="mother",
            start=1.0,
            end=4.5,
            text_original="Did you take your fever medicine today?",
            language="en",
            verified=True,
        ),
        SegmentRecord(
            segment_id="seg_a2",
            conversation_id="conv_au_en",
            turn_index=1,
            source_type="audio",
            speaker="son",
            start=5.0,
            end=8.5,
            text_original="Yes Amma, I took the medicine after lunch.",
            language="en",
            verified=True,
        ),
        SegmentRecord(
            segment_id="seg_u1",
            conversation_id="conv_wa_unver",
            turn_index=0,
            source_type="whatsapp",
            speaker="son",
            date="13/05/24",
            time="8:00 am",
            text_original="மருந்து வாங்க வேண்டும் unverified note",
            language="ta",
            verified=False,
        ),
    ]
    mems = [
        MemoryRecord(
            memory_id="mem_der_1",
            category="career",
            description="Son completed technical interview round calmly.",
            people=["mother", "son"],
            source_conversation="conv_wa_taen",
            source_segments=["seg_w1", "seg_w2"],
            memory_type=MemoryType.DERIVED,
            confidence=0.85,
            language="ta-en",
            date="12/05/24",
        ),
        MemoryRecord(
            memory_id="mem_gen_1",
            category="draft",
            description="Generated synthetic reply about medicine.",
            memory_type=MemoryType.GENERATED,
        ),
    ]
    mgr.ingest_dataset(convs, segs, mems)
    return mgr


@pytest.fixture()
def api_client():
    mgr = _seed_manager()
    app.dependency_overrides[get_memory_manager] = lambda: mgr
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        mgr.close()


def test_health_endpoint_remains_healthy(api_client: TestClient):
    resp = api_client.get("/api/v1/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] in {"ok", "degraded"}
    assert {"mongodb", "qdrant"} <= set(body["services"])


def test_list_conversations_pagination_and_filters(api_client: TestClient):
    all_resp = api_client.get("/api/v1/conversations")
    assert all_resp.status_code == 200
    data = all_resp.json()
    assert data["total"] == 3
    assert len(data["items"]) == 3

    page_resp = api_client.get("/api/v1/conversations", params={"limit": 1, "offset": 1})
    assert page_resp.status_code == 200
    page = page_resp.json()
    assert page["total"] == 3
    assert page["limit"] == 1
    assert page["offset"] == 1
    assert len(page["items"]) == 1

    filtered = api_client.get(
        "/api/v1/conversations",
        params={"source_type": "whatsapp", "speaker": "mother", "verified": True},
    )
    assert filtered.status_code == 200
    f_data = filtered.json()
    assert f_data["total"] == 1
    assert f_data["items"][0]["conversation_id"] == "conv_wa_taen"

    lang_filtered = api_client.get("/api/v1/conversations", params={"language": "en"})
    assert lang_filtered.status_code == 200
    assert [c["conversation_id"] for c in lang_filtered.json()["items"]] == ["conv_au_en"]


def test_get_conversation_detail_and_404(api_client: TestClient):
    ok_resp = api_client.get("/api/v1/conversations/conv_wa_taen")
    assert ok_resp.status_code == 200
    detail = ok_resp.json()
    assert detail["conversation"]["conversation_id"] == "conv_wa_taen"
    assert [t["segment_id"] for t in detail["turns"]] == ["seg_w1", "seg_w2", "seg_w3"]

    missing_resp = api_client.get("/api/v1/conversations/does_not_exist")
    assert missing_resp.status_code == 404


def test_search_memories_modes_citations_and_filters(api_client: TestClient):
    for mode in ("hybrid", "dense", "sparse", "keyword"):
        resp = api_client.get(
            "/api/v1/memories/search",
            params={"q": "technical interview", "mode": mode, "top_k": 5},
        )
        assert resp.status_code == 200
        body = resp.json()
        assert body["mode"] == mode
        assert body["total"] >= 1
        top = body["results"][0]
        assert top["citation"]["conversation_id"] == top["conversation_id"]
        assert top["citation"]["segment_id"] == top["segment_id"]
        assert top["citation"]["timestamp_label"] is not None
        assert len(top["turns"]) >= 1

    # Filters: language, speaker, verified_only, conversation_id
    filt_resp = api_client.get(
        "/api/v1/memories/search",
        params={
            "q": "fever medicine",
            "mode": "hybrid",
            "language": "en",
            "speaker": "mother",
            "verified_only": True,
            "conversation_id": "conv_au_en",
            "memory_type": "verified",
        },
    )
    assert filt_resp.status_code == 200
    filt_body = filt_resp.json()
    assert filt_body["total"] >= 1
    assert all(r["conversation_id"] == "conv_au_en" for r in filt_body["results"])
    assert all(r["source_verified"] is True for r in filt_body["results"])

    # memory_type=derived
    der_resp = api_client.get(
        "/api/v1/memories/search",
        params={"q": "technical interview", "memory_type": "derived"},
    )
    assert der_resp.status_code == 200
    der_body = der_resp.json()
    assert der_body["total"] >= 1
    assert all(r["memory_type"] == "derived" for r in der_body["results"])

    # memory_type=recorded accepted & normalized to verified
    rec_resp = api_client.get(
        "/api/v1/memories/search",
        params={"q": "fever medicine", "memory_type": "recorded"},
    )
    assert rec_resp.status_code == 200
    rec_body = rec_resp.json()
    assert rec_body["total"] >= 1
    assert all(r["memory_type"] == "verified" for r in rec_body["results"])


def test_search_memories_validation_and_generated_rejection(api_client: TestClient):
    gen_resp = api_client.get(
        "/api/v1/memories/search",
        params={"q": "medicine", "memory_type": "generated"},
    )
    assert gen_resp.status_code == 400

    bad_mt_resp = api_client.get(
        "/api/v1/memories/search",
        params={"q": "medicine", "memory_type": "imaginary"},
    )
    assert bad_mt_resp.status_code == 422

    blank_q_resp = api_client.get(
        "/api/v1/memories/search",
        params={"q": "   "},
    )
    assert blank_q_resp.status_code == 422


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: PyMongoError("MongoDB connection refused"),
        lambda: httpx.ConnectError("Qdrant connection refused"),
    ],
)
def test_api_maps_database_connectivity_errors_to_503(exc_factory):
    class _FailingManager:
        def list_conversations(self, **kwargs):
            raise exc_factory()

        def get_conversation_detail(self, conversation_id: str):
            raise exc_factory()

        def search_memories(self, **kwargs):
            raise exc_factory()

    app.dependency_overrides[get_memory_manager] = lambda: _FailingManager()
    try:
        with TestClient(app) as client:
            r1 = client.get("/api/v1/conversations")
            r2 = client.get("/api/v1/conversations/conv_wa_taen")
            r3 = client.get("/api/v1/memories/search", params={"q": "interview"})
            assert r1.status_code == 503
            assert r2.status_code == 503
            assert r3.status_code == 503
    finally:
        app.dependency_overrides.clear()
