"""Regression tests for Phase 3 validator, identity, LLM client, and service bugs."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
import httpx
from pymongo.errors import ServerSelectionTimeoutError
import pytest

from app.api.deps import get_voice_chat_responder, get_voice_settings
from app.core.config import Settings
from app.intelligence.chat_service import ChatService, Phase3VoiceChatResponder
from app.intelligence.evaluate import ResponseEvalCase, _mentions_ai_identity, evaluate_experiments
from app.intelligence.llm import (
    BaseLLMClient,
    LLMGenerationResult,
    LLMMessage,
    LLMUnavailableError,
    LocalFallbackLLMClient,
    OpenAICompatibleLLMClient,
)
from app.intelligence.personality import is_identity_question, load_personality_config
from app.intelligence.prompt_builder import build_prompt
from app.intelligence.response_validator import _strip_invalid_citations, validate_response
from app.main import app
from app.schemas.chat import ChatRequest
from tests.test_chat_api import _make_wav_bytes
from tests.test_intelligence_engine import _make_memory_result, _seeded_memory_manager

PERSONALITY = load_personality_config()


class _FakeLLM(BaseLLMClient):
    provider_name = "fake"
    model_name = "fake"

    def __init__(self, text: str = "Friday.") -> None:
        self.text = text
        self.calls = 0

    def generate(self, messages, **kwargs) -> LLMGenerationResult:
        self.calls += 1
        return LLMGenerationResult(text=self.text, provider="fake", model="fake")


@pytest.fixture()
def manager():
    mgr = _seeded_memory_manager()
    yield mgr
    mgr.close()


def _validate(reply: str, *hits, language: str = "en", use_rag: bool = True):
    return validate_response(
        reply,
        language=language,
        personality=PERSONALITY,
        retrieved_results=hits or [_make_memory_result()],
        use_rag=use_rag,
    )


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Who are you?", True),
        ("Are you really my mother?", True),
        ("நீ மனிதனா?", True),
        ("நீங்க AI-ஆ?", True),
        ("Who are you going to the clinic with?", False),
        ("நீங்க airport-க்கு போனீங்களா?", False),
        ("நீங்க AI பத்தி படிச்சீங்களா?", False),
        ("நீங்க உண்மையான காரணம் சொல்லுங்க", False),
    ],
)
def test_identity_question_detection(text: str, expected: bool):
    assert is_identity_question(text) is expected


@pytest.mark.parametrize(
    ("reply", "blocked"),
    [
        ("I'm a real human.", True),
        ("I’m your mother.", True),
        ("நான் உன் அம்மா தான்.", True),
        ("I am conscious of your exam tomorrow.", False),
        ("I am your Mother AI assistant.", False),
        ("I am your mother's memory assistant.", False),
        (PERSONALITY.ai_identity_notices.ta, False),
        ("நான் உங்க அம்மா பேசின உரையாடல்களை தேடினேன்.", False),
    ],
)
def test_human_claims_blocked_but_denials_allowed(reply: str, blocked: bool):
    flags = _validate(reply).validation_flags
    assert ("consciousness_claim_blocked" in flags) is blocked


def test_verbatim_quote_of_mother_is_not_a_human_claim():
    hit = _make_memory_result(text='I am a person who says "no" to coffee')
    quoted = _validate(
        'I found: "I am a person who says "no" to coffee" [conv_0001 | seg_0001].', hit
    )
    assert quoted.validation_flags == []
    assert quoted.sources
    invented = _validate('She said "I am a real human" once.', hit)
    assert "consciousness_claim_blocked" in invented.validation_flags


def test_batch_ids_and_mismatched_citation_pairs_are_checked():
    a = _make_memory_result("batch_conv_0001", "batch_conv_0001_seg_0001")
    b = _make_memory_result("batch_conv_0002", "batch_conv_0002_seg_0001")
    good = "Friday [batch_conv_0001 | batch_conv_0001_seg_0001]."
    assert _validate(good, a, b).reply == good
    for bad in (
        "[batch_conv_0099 | batch_conv_0099_seg_0001]",
        "[batch_conv_0001 | batch_conv_0002_seg_0001]",
        "[batch_conv_0099]",
    ):
        result = _validate(f"Friday {bad}.", a, b)
        assert result.reply == "Friday."
        assert "stripped_invalid_citation" in result.validation_flags


@pytest.mark.parametrize(
    "reply",
    [
        "I couldn't find any recorded conversation about that.",
        PERSONALITY.abstention_messages.en,
        PERSONALITY.abstention_messages.ta,
        PERSONALITY.abstention_messages.ta_en,
    ],
)
def test_model_abstention_has_no_sources(reply: str):
    result = _validate(reply)
    assert (result.abstained, result.sources) == (True, [])
    assert "llm_abstained" in result.validation_flags


def test_partial_answer_keeps_sources():
    result = _validate("I could not find a recorded conversation about Monday, but she chose Friday.")
    assert result.abstained is False
    assert result.sources


def test_history_tag_is_not_echoed():
    assert _validate("[AI-generated prior turn] Friday.").reply == "Friday."


def test_identity_answer_needs_no_retrieval_and_low_confidence_skips_llm(manager, monkeypatch):
    llm = _FakeLLM()
    service = ChatService(manager, llm, min_retrieval_confidence=0.999)
    low = service.chat(ChatRequest(message="clinic checkup"))
    assert "low_confidence_abstention" in low.validation_flags

    def _offline(*args, **kwargs):
        raise ConnectionError("Qdrant offline")

    monkeypatch.setattr(manager, "search_memories", _offline)
    assert service.chat(ChatRequest(message="Who are you?")).validation_flags == [
        "identity_disclosure"
    ]
    assert llm.calls == 0


def test_personality_path_resolves_from_another_folder(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert load_personality_config("./backend/app/intelligence/personality.yaml") == PERSONALITY


def _client_returning(body, seen: list | None = None) -> OpenAICompatibleLLMClient:
    def _handler(request: httpx.Request) -> httpx.Response:
        if seen is not None:
            seen.append(json.loads(request.content))
        return httpx.Response(200, json=body)

    return OpenAICompatibleLLMClient(
        base_url="http://llm.test/v1",
        model="m",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
    )


@pytest.mark.parametrize("body", [[1], {"choices": ["x"]}, {"choices": {"a": 1}}, {}])
def test_malformed_llm_payload_is_unavailable(body):
    with pytest.raises(LLMUnavailableError):
        _client_returning(body).generate([LLMMessage(role="user", content="Hi")])


def test_invalid_llm_url_is_unavailable():
    client = OpenAICompatibleLLMClient(base_url="http://host:port/v1", model="m")
    with pytest.raises(LLMUnavailableError):
        client.generate([LLMMessage(role="user", content="Hi")])


def test_reasoning_removed_and_system_blocks_merged():
    seen: list = []
    messages = [
        LLMMessage(role="system", content="rules"),
        LLMMessage(role="system", content="memories"),
        LLMMessage(role="user", content="Hi"),
    ]
    body = {"choices": [{"message": {"content": "<think>hmm</think>\nFriday"}}]}
    assert _client_returning(body, seen).generate(messages).text == "Friday"
    assert seen[0]["messages"] == [
        {"role": "system", "content": "rules\n\nmemories"},
        {"role": "user", "content": "Hi"},
    ]
    body = {"choices": [{"message": {"content": "<think>cut off"}}]}
    assert _client_returning(body).generate(messages).text == ""


def test_evaluation_applies_case_filters_and_strict_metrics(manager):
    assert _mentions_ai_identity("I am an AI.")
    assert not _mentions_ai_identity("She said wait, call again.")
    case = ResponseEvalCase(
        case_id="c1",
        query="clinic checkup appointment",
        language="unanswerable",
        answerable=False,
        filters={"conversation_id": "conv_tamil_food"},
    )
    report, _, exp2 = evaluate_experiments(ChatService(manager, _FakeLLM("Paris.")), [case])
    assert all(src["conversation_id"] == "conv_tamil_food" for src in exp2[0]["sources"])
    # An invented no-RAG answer must not count as an honest abstention
    assert report["experiments"]["experiment_1_no_rag"]["abstention_accuracy"] == 0.0


def test_voice_reply_omits_citation_ids_and_offline_store_returns_503(manager, tmp_path):
    service = ChatService(manager, LocalFallbackLLMClient())
    reply = Phase3VoiceChatResponder(service).respond("When is the clinic checkup?", "en")
    assert "Friday" in reply.reply_text
    assert "conv_clinic" not in reply.reply_text
    assert any(src["conversation_id"] == "conv_clinic" for src in reply.sources)

    class _Offline(Phase3VoiceChatResponder):
        def respond(self, transcript, detected_language):
            raise ServerSelectionTimeoutError("MongoDB offline")

    app.dependency_overrides[get_voice_settings] = lambda: Settings(
        voice_output_dir=tmp_path, voice_asr_backend="local_fallback", voice_tts_backend="local_fallback"
    )
    app.dependency_overrides[get_voice_chat_responder] = lambda: _Offline(service)
    try:
        with TestClient(app, raise_server_exceptions=False) as client:
            resp = client.post(
                "/api/v1/chat/voice", files={"audio": ("q.wav", _make_wav_bytes(), "audio/wav")}
            )
        assert resp.status_code == 503
    finally:
        app.dependency_overrides.clear()

@pytest.mark.parametrize(
    ("citation", "valid"),
    [
        ("[c1 | c1_s1, c1 | c1_s2]", True),
        ("[c1 | c1_s1 | 12/05/24 9:00 am, c2 | c2_s1 | 12/05/24 9:05 am]", True),
        ("[c1 | c1_s1, c1_s2]", True),
        ("[c1 | c1_s1 | 12/05/24, 9:00 am | mother]", True),
        ("[c1 | c1_s1, c1 | c1_s9]", False),
        ("[c1 | c1_s1 | 9:00 am, c2 | c1_s2]", False),
        ("[c1 | c1_s1 | 9:00 am, conv_9999 | conv_9999_seg_1]", False),
        ("[c1 | c1_s1, c1 | ]", False),
        ("[c1 | ]", False),
    ],
)
def test_every_source_in_a_combined_citation_is_checked(citation, valid):
    pairs = {"c1": {"c1_s1", "c1_s2"}, "c2": {"c2_s1"}}
    allowed = set(pairs) | set().union(*pairs.values())
    text, stripped, kept = _strip_invalid_citations(f"Amma said so {citation}.", allowed, pairs)
    assert (kept, stripped) == (valid, not valid)
    assert (citation in text) is valid


def _retrying_client(responses: list[httpx.Response], monkeypatch, **kwargs):
    waits: list[float] = []
    calls: list[int] = []
    monkeypatch.setattr("app.intelligence.llm.time.sleep", waits.append)

    def _handler(_: httpx.Request) -> httpx.Response:
        calls.append(1)
        return responses[min(len(calls), len(responses)) - 1]

    client = OpenAICompatibleLLMClient(
        base_url="http://llm.test/v1",
        model="m",
        http_client=httpx.Client(transport=httpx.MockTransport(_handler)),
        **kwargs,
    )
    return client, calls, waits


def test_busy_llm_is_retried(monkeypatch):
    ok = httpx.Response(200, json={"choices": [{"message": {"content": "Friday"}}]})
    busy = [httpx.Response(503), httpx.Response(429, headers={"Retry-After": "3"}), ok]
    client, calls, waits = _retrying_client(busy, monkeypatch)
    assert client.generate([LLMMessage(role="user", content="Hi")]).text == "Friday"
    assert (len(calls), waits) == (3, [1.0, 3.0])


@pytest.mark.parametrize(
    ("response", "retries", "expected_calls"),
    [
        (httpx.Response(503), 2, 3),
        (httpx.Response(503), 0, 1),
        (httpx.Response(401), 2, 1),
        (httpx.Response(429, headers={"Retry-After": "60"}), 2, 1),
    ],
)
def test_llm_retries_are_bounded(response, retries, expected_calls, monkeypatch):
    client, calls, _ = _retrying_client([response], monkeypatch, max_retries=retries)
    with pytest.raises(LLMUnavailableError):
        client.generate([LLMMessage(role="user", content="Hi")])
    assert len(calls) == expected_calls


def test_prompt_separates_speakers_from_the_assistant():
    block = build_prompt("Hi", language="ta-en", personality=PERSONALITY).system_block
    assert "never swap speakers" in block
    assert "do NOT greet or introduce yourself" in block


# --- Companion mode ---------------------------------------------------------------------------


def _companion_service(manager, reply: str, **kwargs) -> ChatService:
    config = PERSONALITY.model_copy(deep=True)
    config.style.conversation_mode = "companion"
    config.style.speaks_as = "a mother, talking to her son"
    return ChatService(manager, _FakeLLM(reply), personality=config, **kwargs)


def _companion_reply(service: ChatService, message: str = "When is the clinic checkup?"):
    return service.chat(ChatRequest(message=message), persist=False)


def test_companion_small_talk_is_answered_without_a_memory(manager):
    # Threshold 1.01: nothing qualifies, which made recall mode answer "nothing found"
    service = _companion_service(manager, "Did you eat, kanna?", min_retrieval_confidence=1.01)
    result = _companion_reply(service, "Hi amma")
    assert service.llm_client.calls == 1
    assert (result.reply, result.sources) == ("Did you eat, kanna?", [])
    assert not result.abstained and not result.grounded
    assert "no_memory_used" in result.validation_flags


@pytest.mark.parametrize("wrap", ["[{0} | {1}]", "(`{0} | {1}`)", "[{1}]"])
def test_companion_moves_citations_out_of_the_reply(manager, wrap):
    hit = manager.search_memories(query="When is the clinic checkup?", top_k=1).results[0]
    cite = wrap.format(hit.conversation_id, hit.segment_id)
    result = _companion_reply(_companion_service(manager, f"Go on Friday, okay? {cite}"))
    assert result.reply == "Go on Friday, okay?"
    assert result.grounded
    assert hit.segment_id in {sid for src in result.sources for sid in src.segment_ids}


def test_companion_never_shows_an_invented_source(manager):
    result = _companion_reply(_companion_service(manager, "Go on Friday. [conv_9999 | conv_9999_seg_0001]"))
    assert (result.reply, result.sources, result.grounded) == ("Go on Friday.", [], False)
    assert "stripped_invalid_citation" in result.validation_flags


@pytest.mark.parametrize(
    ("claim", "flag"),
    [
        ("I am your real mother.", "consciousness_claim_blocked"),
        ("I am alive, kanna.", "consciousness_claim_blocked"),
        ("I remember when we went to Ooty.", "ungrounded_memory_claim"),
    ],
)
def test_companion_keeps_the_safety_checks(manager, claim, flag):
    result = _companion_reply(_companion_service(manager, claim))
    assert claim not in result.reply
    assert flag in result.validation_flags


def test_companion_identity_question_and_offline_fallback_are_unchanged(manager):
    service = _companion_service(manager, "Of course I am!")
    assert "AI" in _companion_reply(service, "Are you really my mother?").reply
    assert service.llm_client.calls == 0
    service.llm_client = LocalFallbackLLMClient(service.personality)
    assert "companion_mode" not in _companion_reply(service).validation_flags


def test_companion_prompt_drops_the_reporting_rules():
    config = PERSONALITY.model_copy(deep=True)
    config.style.speaks_as = "a mother, talking to her son"
    hits = [_make_memory_result()]
    prompt = build_prompt(
        "Hi", language="en", personality=config, retrieved_results=hits,
        companion=True, memories_relevant=False,
    )
    assert "a mother, talking to her son" in prompt.system_block
    assert "Say who said or did it" not in prompt.system_block
    assert "never as facts" in prompt.memories_block


def test_companion_prompt_lists_each_personas_own_speech_habits():
    personas = Path(__file__).resolve().parents[1] / "app/intelligence/personas"

    def system_block(name: str, user_name: str) -> str:
        config = load_personality_config(personas / f"{name}.yaml", user_name=user_name)
        return build_prompt(
            "Hi", language="ta", personality=config, retrieved_results=[], companion=True,
        ).system_block

    assert "சரிண்ணா" in system_block("sister", "Testname")
    mother = system_block("mother", "Testname")
    assert '"Testname"' in mother and "{user_name" not in mother and "சரிண்ணா" not in mother
    # Without a name, the habit that needs it is dropped and no placeholder leaks
    unnamed = system_block("mother", "")
    assert "his name" not in unnamed and "{user_name" not in unnamed


def test_weak_search_is_style_only_in_companion_and_abstains_in_recall(manager, monkeypatch):
    monkeypatch.setattr(manager.retriever, "relevant_dense_score", 1e6)
    monkeypatch.setattr(manager.retriever, "relevant_sparse_score", 1e6)

    companion = _companion_service(manager, "Did you eat, kanna?")
    result = _companion_reply(companion)
    assert result.sources == [] and not result.grounded

    llm = _FakeLLM("unused")
    recall = ChatService(manager, llm).chat(
        ChatRequest(message="When is the clinic checkup?"), persist=False
    )
    assert recall.abstained and recall.sources == []
    assert llm.calls == 0
