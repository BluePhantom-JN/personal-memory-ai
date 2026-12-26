"""Unit tests for Phase 3 intelligence engine modules."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from app.core.config import Settings
from app.intelligence.chat_service import ChatService, Phase3VoiceChatResponder
from app.intelligence.llm import (
    LLMConfigurationError,
    LLMMessage,
    LLMUnavailableError,
    LocalFallbackLLMClient,
    OpenAICompatibleLLMClient,
    create_llm_client,
)
from app.intelligence.personality import (
    format_personality_block,
    load_personality_config,
    resolve_response_language,
)
from app.intelligence.prompt_builder import build_prompt
from app.intelligence.response_validator import extract_chat_sources, validate_response
from app.memory.memory_manager import MemoryManager
from app.schemas.chat import ChatRequest
from app.schemas.memory import (
    ConversationRecord,
    MemoryCitation,
    MemorySearchResult,
    MemoryType,
    PersonalityObservationRecord,
    SegmentRecord,
    TurnRecord,
)


def _make_memory_result(
    conv_id: str = "conv_0001",
    seg_id: str = "seg_0001",
    speaker: str = "mother",
    text: str = "சாப்பிட்டியா? காலையில இட்லி சாப்பிடு.",
    *,
    memory_type: MemoryType = MemoryType.VERIFIED,
    confidence: float = 0.85,
    language: str = "ta",
    start_time: float | None = 1.5,
    end_time: float | None = 4.5,
) -> MemorySearchResult:
    turn = TurnRecord(
        segment_id=seg_id,
        conversation_id=conv_id,
        speaker=speaker,
        text_original=text,
        language=language,
        start=start_time,
        end=end_time,
        verified=True,
    )
    citation = MemoryCitation(
        conversation_id=conv_id,
        segment_id=seg_id,
        segment_ids=[seg_id],
        start_time=start_time,
        end_time=end_time,
        timestamp_label=f"{start_time:.2f}s - {end_time:.2f}s" if start_time is not None else None,
    )
    return MemorySearchResult(
        chunk_id=f"chunk_{conv_id}_{seg_id}",
        conversation_id=conv_id,
        segment_id=seg_id,
        segment_ids=[seg_id],
        speakers=[speaker],
        language=language,
        memory_type=memory_type,
        confidence=confidence,
        score=0.9,
        source_verified=True,
        start_time=start_time,
        end_time=end_time,
        timestamp_label=citation.timestamp_label,
        citation=citation,
        text=f"{speaker}: {text}",
        turns=[turn],
    )


def _seeded_memory_manager() -> MemoryManager:
    cfg = Settings(embedding_backend="local_fallback")
    manager = MemoryManager.from_settings(cfg, use_in_memory=True)
    convs = [
        ConversationRecord(
            conversation_id="conv_clinic",
            source_file="synthetic_clinic.wav",
            source_type="audio",
            language="en",
            date="2024-06-10",
            speakers=["mother", "son"],
            message_count=3,
            verified=True,
            memory_type=MemoryType.VERIFIED,
            topic="clinic",
        ),
        ConversationRecord(
            conversation_id="conv_tamil_food",
            source_file="synthetic_food.txt",
            source_type="whatsapp",
            language="ta",
            date="2024-06-12",
            speakers=["mother", "son"],
            message_count=3,
            verified=True,
            memory_type=MemoryType.VERIFIED,
            topic="food",
        ),
    ]
    segs = [
        SegmentRecord(
            segment_id="seg_c1",
            conversation_id="conv_clinic",
            turn_index=0,
            speaker="son",
            start=0.0,
            end=3.0,
            text_original="When is the clinic checkup appointment?",
            language="en",
            verified=True,
            memory_type=MemoryType.VERIFIED,
        ),
        SegmentRecord(
            segment_id="seg_c2",
            conversation_id="conv_clinic",
            turn_index=1,
            speaker="mother",
            start=3.1,
            end=7.0,
            text_original="The clinic checkup appointment is Friday morning at 9 am.",
            language="en",
            verified=True,
            memory_type=MemoryType.VERIFIED,
        ),
        SegmentRecord(
            segment_id="seg_c3",
            conversation_id="conv_clinic",
            turn_index=2,
            speaker="son",
            start=7.1,
            end=10.0,
            text_original="Okay I will book a cab for the clinic checkup.",
            language="en",
            verified=True,
            memory_type=MemoryType.VERIFIED,
        ),
        SegmentRecord(
            segment_id="seg_t1",
            conversation_id="conv_tamil_food",
            turn_index=0,
            speaker="mother",
            date="2024-06-12",
            time="8:00 am",
            text_original="காலைல இட்லி சாப்பிட்டியா?",
            language="ta",
            verified=True,
            memory_type=MemoryType.VERIFIED,
        ),
        SegmentRecord(
            segment_id="seg_t2",
            conversation_id="conv_tamil_food",
            turn_index=1,
            speaker="son",
            date="2024-06-12",
            time="8:02 am",
            text_original="ஆமா அம்மா, இப்போ சாப்பிட்டேன்.",
            language="ta",
            verified=True,
            memory_type=MemoryType.VERIFIED,
        ),
        SegmentRecord(
            segment_id="seg_t3",
            conversation_id="conv_tamil_food",
            turn_index=2,
            speaker="mother",
            date="2024-06-12",
            time="8:03 am",
            text_original="நல்லது, நேரத்துக்கு தண்ணி குடி.",
            language="ta",
            verified=True,
            memory_type=MemoryType.VERIFIED,
        ),
    ]
    obs = [
        PersonalityObservationRecord(
            observation_id="obs_001",
            pattern="Checks on meals and hydration warmly",
            category="care",
            evidence_conversations=["conv_tamil_food"],
            evidence_segments=["seg_t1", "seg_t3"],
            language="ta",
            confidence=0.95,
        )
    ]
    manager.ingest_dataset(convs, segs, observations=obs, show_progress=False)
    return manager


def test_load_personality_config_and_language_helpers(tmp_path: Path):
    cfg = load_personality_config()
    assert cfg.memory_rules.invent_personal_history is False
    assert cfg.disclosure_rules.disclose_ai_identity is True
    assert cfg.disclosure_rules.do_not_claim_consciousness is True
    assert "tamil" in cfg.supported_languages
    assert "english" in cfg.supported_languages
    assert "tamil_english_mixed" in cfg.supported_languages

    assert resolve_response_language("வணக்கம் அம்மா", "auto") == "ta"
    assert resolve_response_language("When is the clinic visit?", "auto") == "en"
    assert resolve_response_language("Morning coffee ready-ஆ?", "auto") == "ta-en"
    assert resolve_response_language("hello", "ta") == "ta"

    block = format_personality_block(
        cfg,
        "ta-en",
        observations=[{"pattern": "Warm check-ins", "evidence_conversations": ["conv_1"]}],
    )
    assert "Warm check-ins [evidence: conv_1]" in block
    assert "invent_personal_history=False" in block

    with pytest.raises(FileNotFoundError):
        load_personality_config(tmp_path / "missing_personality.yaml")


def test_prompt_builder_separates_four_blocks_and_filters_generated():
    personality = load_personality_config()
    verified_hit = _make_memory_result("conv_01", "seg_01", text="Original Tamil இட்லி line")
    generated_hit = _make_memory_result(
        "conv_fake", "seg_fake", text="AI hallucinated line", memory_type=MemoryType.GENERATED
    )
    prompt = build_prompt(
        "இட்லி பற்றி பேசினோமா?",
        language="ta",
        personality=personality,
        retrieved_results=[verified_hit, generated_hit],
        history_records=[{"user_message": "Hi", "assistant_reply": "Hello"}],
        observations=[{"pattern": "Concise replies", "evidence_conversations": ["conv_01"]}],
        use_rag=True,
    )

    assert "SYSTEM SAFETY & GROUNDING RULES" in prompt.system_block
    assert "PERSONALITY CONFIGURATION" in prompt.personality_block
    assert "Concise replies" in prompt.personality_block
    assert "Original Tamil இட்லி line" in prompt.memories_block
    assert "AI hallucinated line" not in prompt.memories_block
    assert prompt.user_turn_block == "இட்லி பற்றி பேசினோமா?"
    assert len(prompt.eligible_results) == 1
    assert "[AI-generated prior turn]" in prompt.history_messages[1].content
    # Original text was never mutated
    assert verified_hit.turns[0].text_original == "Original Tamil இட்லி line"


def test_response_validator_enforces_abstention_citations_and_safety():
    personality = load_personality_config()
    hit = _make_memory_result("conv_real", "seg_real", text="Friday morning clinic visit")

    # 1. No memories -> honest abstention
    r_empty = validate_response(
        "You went on Sunday.",
        language="en",
        personality=personality,
        retrieved_results=[],
        use_rag=True,
    )
    assert r_empty.abstained is True
    assert r_empty.grounded is True
    assert r_empty.sources == []
    assert "no_matching_memory" in r_empty.validation_flags

    # 2. Low confidence -> honest abstention
    low_hit = _make_memory_result("conv_low", "seg_low", confidence=0.1)
    r_low = validate_response(
        "Some reply",
        language="en",
        personality=personality,
        retrieved_results=[low_hit],
        use_rag=True,
        min_retrieval_confidence=0.25,
    )
    assert r_low.abstained is True
    assert "low_confidence_abstention" in r_low.validation_flags

    # 3. Fabricated citation IDs stripped while real citation kept
    r_cite = validate_response(
        "Checkup is Friday [conv_real | seg_real] and also [conv_fake | seg_999].",
        language="en",
        personality=personality,
        retrieved_results=[hit],
        use_rag=True,
    )
    assert r_cite.abstained is False
    assert "stripped_invalid_citation" in r_cite.validation_flags
    assert "conv_fake" not in r_cite.reply
    assert "conv_real" in r_cite.reply
    assert [s.conversation_id for s in r_cite.sources] == ["conv_real"]

    # 4. Consciousness claim blocked in English and Tamil
    r_cons_en = validate_response(
        "I am a real human and I am conscious.",
        language="en",
        personality=personality,
        retrieved_results=[hit],
        use_rag=True,
    )
    assert "consciousness_claim_blocked" in r_cons_en.validation_flags
    assert r_cons_en.sources == []
    assert "AI-generated" in r_cons_en.reply

    r_cons_ta = validate_response(
        "நான் ஒரு உண்மையான மனிதன்.",
        language="ta",
        personality=personality,
        retrieved_results=[hit],
        use_rag=True,
    )
    assert "consciousness_claim_blocked" in r_cons_ta.validation_flags

    # 5. Experiment 1 (no RAG): ungrounded memory claim blocked
    r_no_rag = validate_response(
        "In our recorded call yesterday you told me everything.",
        language="en",
        personality=personality,
        retrieved_results=[],
        use_rag=False,
    )
    assert r_no_rag.abstained is True
    assert r_no_rag.grounded is False
    assert "ungrounded_memory_claim" in r_no_rag.validation_flags

    # 6. Generated memories filtered before attaching sources
    gen_hit = _make_memory_result("conv_gen", "seg_gen", memory_type=MemoryType.GENERATED)
    assert extract_chat_sources([gen_hit, hit])[0].conversation_id == "conv_real"
    r_gen = validate_response(
        "Reply",
        language="en",
        personality=personality,
        retrieved_results=[gen_hit],
        use_rag=True,
    )
    assert "filtered_generated_memory" in r_gen.validation_flags
    assert r_gen.abstained is True


def test_openai_compatible_llm_client_and_provider_factory():
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("authorization")
        captured["body"] = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5:7b",
                "choices": [{"message": {"content": "வணக்கம்!"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            },
        )

    http_client = httpx.Client(transport=httpx.MockTransport(handler))
    cfg = Settings(
        llm_provider="openai_compatible",
        llm_base_url="http://127.0.0.1:11434/v1",
        llm_model="qwen2.5:7b",
        llm_api_key="test-token",
    )
    client = create_llm_client(cfg, http_client=http_client)
    assert isinstance(client, OpenAICompatibleLLMClient)
    res = client.generate([LLMMessage(role="user", content="Hi")], language="ta")
    assert res.text == "வணக்கம்!"
    assert res.model == "qwen2.5:7b"
    assert res.usage["total_tokens"] == 25
    assert captured["url"] == "http://127.0.0.1:11434/v1/chat/completions"
    assert captured["auth"] == "Bearer test-token"

    # Unknown provider -> LLMConfigurationError
    with pytest.raises(LLMConfigurationError):
        create_llm_client(Settings(llm_provider="unknown_vendor"))

    # Explicit remote provider with missing URL must NOT silently fall back
    missing_url_client = create_llm_client(
        Settings(llm_provider="colab_http", llm_base_url=None, llm_model="llama3")
    )
    with pytest.raises(LLMUnavailableError):
        missing_url_client.generate([LLMMessage(role="user", content="Hi")])

    # Legacy "local_or_api" without URL selects LocalFallbackLLMClient
    auto_client = create_llm_client(Settings(llm_provider="local_or_api", llm_base_url=None))
    assert isinstance(auto_client, LocalFallbackLLMClient)

    # HTTP 500 -> LLMUnavailableError
    err_client = httpx.Client(
        transport=httpx.MockTransport(lambda _: httpx.Response(500, text="server error"))
    )
    failing = OpenAICompatibleLLMClient(
        base_url="http://127.0.0.1:9999/v1",
        model="gemma2",
        http_client=err_client,
    )
    with pytest.raises(LLMUnavailableError):
        failing.generate([LLMMessage(role="user", content="Hi")])


def test_chat_service_and_phase3_voice_adapter_and_generated_guard():
    manager = _seeded_memory_manager()
    try:
        service = ChatService(
            memory_manager=manager,
            llm_client=LocalFallbackLLMClient(),
        )

        # Grounded English query
        resp = service.chat(
            ChatRequest(message="When is the clinic checkup appointment?", session_id="s1")
        )
        assert resp.grounded is True
        assert resp.abstained is False
        assert resp.memory_type == "generated"
        assert resp.ai_generated is True
        assert resp.ai_generated_label == "AI-generated"
        assert any(src.conversation_id == "conv_clinic" for src in resp.sources)
        assert manager.mongo.count_chat_history() == 1

        # Stored provenance roundtrip
        stored = service.get_chat_sources(resp.chat_id)
        assert stored is not None
        assert stored.chat_id == resp.chat_id
        assert stored.memory_type == "generated"
        assert stored.sources == resp.sources

        # Unanswerable query abstains honestly
        unans = service.chat(
            ChatRequest(message="Tell me about scuba diving in Antarctica?", session_id="s1")
        )
        assert unans.abstained is True
        assert unans.sources == []
        assert manager.mongo.count_chat_history() == 2

        # Direct identity question gives transparent AI disclosure without mis-abstaining
        ident = service.chat(
            ChatRequest(message="Are you a real human or an AI?", session_id="s1")
        )
        assert ident.abstained is False
        assert ident.grounded is True
        assert ident.sources == []
        assert "identity_disclosure" in ident.validation_flags
        assert "AI-generated" in ident.reply
        assert manager.mongo.count_chat_history() == 3

        # Phase 3 voice responder adapter
        voice_adapter = Phase3VoiceChatResponder(service, session_id="voice_s1")
        voice_reply = voice_adapter.respond("காலைல இட்லி சாப்பிட்டியா?", "ta")
        assert voice_reply.responder_mode == "phase3_rag_llm"
        assert voice_reply.memory_type == "generated"
        assert voice_reply.ai_generated is True
        assert any(src["conversation_id"] == "conv_tamil_food" for src in voice_reply.sources)

        # MongoDB chat_history refuses non-generated records
        with pytest.raises(ValueError):
            manager.mongo.save_chat_record(
                {
                    "chat_id": "bad_chat",
                    "session_id": "s1",
                    "user_message": "hi",
                    "assistant_reply": "hello",
                    "memory_type": "verified",
                    "ai_generated": True,
                }
            )
    finally:
        manager.close()
