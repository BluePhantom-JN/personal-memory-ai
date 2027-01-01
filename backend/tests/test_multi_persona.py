"""Personas must never see each other's memories, chats, personality, or voice."""

from __future__ import annotations

import importlib.util
import io
import json
from pathlib import Path
import wave

from fastapi.testclient import TestClient
import pytest
import yaml

from app.api import deps
from app.core import personas as personas_module
from app.core.config import Settings, get_settings
from app.core.personas import (
    UnknownPersonaError,
    get_persona_registry,
    settings_for_persona,
)
from app.intelligence.personality import is_identity_question, load_personality_config
from app.intelligence.response_validator import validate_response
from app.main import app
from app.memory import loader
from app.memory.memory_manager import MemoryManager
from app.voice.tts import ColabHTTPTTSBackend

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_REGISTRY = REPO_ROOT / "backend/app/core/personas.yaml"
API = "/api/v1"


def _wav(seconds: float = 0.5) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x10\x00\xf0" * int(seconds * 8000))
    return buf.getvalue()


def _call(primary: str, counterpart: str, fact: str) -> tuple[list[dict], list[dict]]:
    """One call per persona. The IDs are identical on purpose, as in real batch transcripts."""
    turns = [(counterpart, "Where is the spare house key kept these days?"), (primary, fact)]
    conversation = {
        "conversation_id": "batch_conv_0001",
        "source_file": f"{primary}.wav",
        "source_type": "audio",
        "speakers": [primary, counterpart],
        "verified": True,
    }
    segments = [
        {
            "conversation_id": "batch_conv_0001",
            "segment_id": f"batch_conv_0001_seg_{i:04d}",
            "turn_index": i,
            "speaker": speaker,
            "start": float(i),
            "end": i + 1.0,
            "text_original": text,
            "language": "en",
            "source_type": "audio",
            "verified": True,
        }
        for i, (speaker, text) in enumerate(turns)
    ]
    return [conversation], segments


FACTS = {
    "mother": "The spare house key is under the jasmine pot.",
    "sister": "The spare house key is inside the guitar case.",
}


@pytest.fixture()
def settings(tmp_path: Path, monkeypatch) -> Settings:
    data = yaml.safe_load(REAL_REGISTRY.read_text(encoding="utf-8"))
    for persona_id, entry in data["personas"].items():
        for field in ("curated_dir", "voice_output_dir", "voice_reference_dir"):
            entry[field] = str(tmp_path / persona_id / field)
    registry = tmp_path / "personas.yaml"
    registry.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    cfg = Settings(
        personas_config_path=registry,
        embedding_backend="local_fallback",
        llm_provider="local_fallback",
        voice_asr_backend="local_fallback",
        voice_tts_backend="local_fallback",
        voice_chat_responder="phase3",
    )
    monkeypatch.setattr(deps, "get_settings", lambda: cfg)
    return cfg


@pytest.fixture()
def client(settings: Settings, monkeypatch):
    """The real dependency graph, with each persona's stores created in memory."""
    build = MemoryManager.from_settings

    def _in_memory(cfg, *, use_in_memory=False, embedder=None):
        return build(cfg, use_in_memory=True, embedder=embedder)

    monkeypatch.setattr(deps.MemoryManager, "from_settings", _in_memory)
    deps.clear_memory_manager_cache()
    for persona in get_persona_registry(settings):
        conversations, segments = _call(
            persona.primary_speaker, persona.counterpart_speaker, FACTS[persona.persona_id]
        )
        deps.get_memory_manager(persona).ingest_dataset(
            conversations,
            segments,
            observations=[
                {
                    "observation_id": "obs_1",
                    "pattern": f"pattern of {persona.persona_id}",
                    "evidence_conversations": ["batch_conv_0001"],
                }
            ],
            show_progress=False,
        )
    with TestClient(app) as test_client:
        yield test_client
    deps.clear_memory_manager_cache()


def _manager(settings: Settings, persona_id: str) -> MemoryManager:
    return deps.get_memory_manager(get_persona_registry(settings).get(persona_id))


# --- Registry -------------------------------------------------------------------------------


def test_registry_defaults_to_mother_and_keeps_her_legacy_names():
    registry = get_persona_registry(Settings(personas_config_path=REAL_REGISTRY))
    mother, sister = registry.get("mother"), registry.get(" Sister ")
    assert Settings().default_persona_id == "mother"
    assert (mother.mongodb_db_name, mother.qdrant_collection) == ("mother_ai", "mother_ai_memories")
    assert (sister.mongodb_db_name, sister.qdrant_collection) == ("sister_ai", "sister_ai_memories")
    assert sister.curated_dir == REPO_ROOT / "data/curated/sister"
    assert (sister.primary_speaker, sister.counterpart_speaker) == ("sister", "brother")
    for persona in registry:
        assert load_personality_config(persona.personality_config_path).role_label
        assert {p.language for p in persona.example_prompts} == {"en", "ta", "ta-en"}
    with pytest.raises(UnknownPersonaError, match="mother, sister"):
        registry.get("father")


@pytest.mark.parametrize("field", personas_module._EXCLUSIVE_FIELDS)
def test_registry_refuses_personas_that_share_data(tmp_path: Path, field: str):
    data = yaml.safe_load(REAL_REGISTRY.read_text(encoding="utf-8"))
    data["personas"]["sister"][field] = data["personas"]["mother"][field]
    path = tmp_path / "personas.yaml"
    path.write_text(yaml.safe_dump(data), encoding="utf-8")
    with pytest.raises(ValueError, match=f"share {field}"):
        get_persona_registry(Settings(personas_config_path=path))


def test_legacy_env_settings_change_only_the_mother(tmp_path: Path):
    clip = tmp_path / "mother.wav"
    cfg = Settings(
        personas_config_path=REAL_REGISTRY,
        mongodb_db_name="custom_db",
        voice_default_reference_audio=clip,
    )
    registry = get_persona_registry(cfg)
    mother = settings_for_persona(cfg, registry.get("mother"))
    sister = settings_for_persona(cfg, registry.get("sister"))
    assert (mother.mongodb_db_name, mother.voice_default_reference_audio) == ("custom_db", clip)
    assert sister.mongodb_db_name == "sister_ai"
    assert sister.voice_default_reference_audio != clip

    clash = cfg.model_copy(update={"mongodb_db_name": "sister_ai"})
    with pytest.raises(ValueError, match="MONGODB_DB_NAME"):
        settings_for_persona(clash, registry.get("mother"))


def test_reference_clip_is_chosen_per_persona(settings: Settings, monkeypatch, tmp_path: Path):
    monkeypatch.setenv(
        "VOICE_REFERENCE_CLIPS", '{"mother": "mother_ref_04", "Sister": "sister_ref_05.wav"}'
    )
    chosen = Settings().voice_reference_clips
    cfg = settings.model_copy(
        update={
            "voice_reference_clips": chosen,
            "voice_default_reference_audio": tmp_path / "old.wav",
        }
    )
    registry = get_persona_registry(cfg)
    for persona_id, clip in (("mother", "mother_ref_04.wav"), ("sister", "sister_ref_05.wav")):
        persona = registry.get(persona_id)
        persona.voice_reference_dir.mkdir(parents=True)
        # The chosen clip wins over the first one, even while its file is missing.
        (persona.voice_reference_dir / f"{persona_id}_ref_01.wav").write_bytes(_wav())
        scoped = settings_for_persona(cfg, persona)
        assert scoped.voice_default_reference_audio == persona.voice_reference_dir / clip

    # A persona without an entry keeps its earlier default.
    only_mother = cfg.model_copy(update={"voice_reference_clips": {"mother": "mother_ref_04"}})
    sister = settings_for_persona(only_mother, registry.get("sister"))
    assert sister.voice_default_reference_audio.name == "sister_ref_01.wav"


@pytest.mark.parametrize("name", ["mother_ref_01", "../sister_ref_01", "sister_ref_../x", ""])
def test_reference_clip_must_be_the_personas_own(settings: Settings, name: str):
    cfg = settings.model_copy(update={"voice_reference_clips": {"sister": name}})
    with pytest.raises(ValueError, match="VOICE_REFERENCE_CLIPS"):
        settings_for_persona(cfg, get_persona_registry(cfg).get("sister"))


def test_missing_chosen_clip_is_reported(client, settings, monkeypatch):
    cfg = settings.model_copy(update={"voice_reference_clips": {"sister": "sister_ref_99"}})
    monkeypatch.setattr(deps, "get_settings", lambda: cfg)
    response = client.post(f"{API}/voice/synthesize", json={"text": "hi", "persona_id": "sister"})
    assert response.status_code == 400 and "sister_ref_99" in response.json()["detail"]


# --- Memory and chat isolation ----------------------------------------------------------------


def test_personas_share_one_embedder_but_no_store(client, settings):
    mother, sister = _manager(settings, "mother"), _manager(settings, "sister")
    assert mother is _manager(settings, "mother")
    assert mother.embedder is sister.embedder
    assert mother.mongo is not sister.mongo
    assert mother.qdrant.collection_name != sister.qdrant.collection_name


@pytest.mark.parametrize(("persona", "other"), [("mother", "sister"), ("sister", "mother")])
def test_search_conversations_and_chat_never_cross(client, settings, persona, other):
    params = {"persona_id": persona}
    found = client.get(f"{API}/memories/search", params={"q": "spare house key", **params})
    listed = client.get(f"{API}/conversations", params=params)
    detail = client.get(f"{API}/conversations/batch_conv_0001", params=params)
    chat = client.post(
        f"{API}/chat", json={"message": "Where is the spare house key?", "session_id": "s", **params}
    )
    for response in (found, listed, detail, chat):
        assert response.status_code == 200, response.text
        assert FACTS[other] not in response.text
        assert f'"{other}"' not in response.text
    assert FACTS[persona] in found.text and FACTS[persona] in detail.text
    body = chat.json()
    assert body["persona_id"] == persona and body["sources"]

    sources = f"{API}/chat/{body['chat_id']}/sources"
    assert client.get(sources, params=params).json()["persona_id"] == persona
    assert client.get(sources, params={"persona_id": other}).status_code == 404
    # The same session_id in the other persona starts with no history.
    assert len(_manager(settings, persona).mongo.get_chat_history("s", limit=5)) == 1
    assert _manager(settings, other).mongo.get_chat_history("s", limit=5) == []


def test_prompt_uses_own_personality_and_observations(client, settings, monkeypatch):
    prompts: list[str] = []
    fallback = deps.LocalFallbackLLMClient
    generate = fallback.generate

    def _spy(self, messages, **kwargs):
        prompts.append("\n".join(m.content for m in messages))
        return generate(self, messages, **kwargs)

    monkeypatch.setattr(fallback, "generate", _spy)
    for persona in ("mother", "sister"):
        client.post(f"{API}/chat", json={"message": "spare house key", "persona_id": persona})
    assert "You are Mother AI" in prompts[0] and "pattern of mother" in prompts[0]
    assert "You are Sister AI" in prompts[1] and "pattern of sister" in prompts[1]
    assert "mother" not in prompts[1].lower()


def test_missing_persona_means_mother_and_unknown_is_refused(client):
    assert FACTS["mother"] in client.get(f"{API}/conversations/batch_conv_0001").text
    assert client.post(f"{API}/chat", json={"message": "hi"}).json()["persona_id"] == "mother"

    for value in ("father", ""):
        for response in (
            client.get(f"{API}/conversations", params={"persona_id": value}),
            client.get(f"{API}/memories/search", params={"q": "key", "persona_id": value}),
            client.post(f"{API}/chat", json={"message": "hi", "persona_id": value}),
            client.post(f"{API}/voice/synthesize", json={"text": "hi", "persona_id": value}),
            client.get(f"{API}/voice/audio/voice_1", params={"persona_id": value}),
            client.post(
                f"{API}/chat/voice",
                data={"persona_id": value},
                files={"audio": ("q.wav", _wav(), "audio/wav")},
            ),
        ):
            assert response.status_code == 404, response.text
            assert "Unknown persona_id" in response.json()["detail"]

    clash = client.post(
        f"{API}/chat", params={"persona_id": "mother"}, json={"message": "hi", "persona_id": "sister"}
    )
    assert clash.status_code == 400
    assert client.post(f"{API}/chat", json={"message": "hi", "persona_id": 5}).status_code == 422


def test_persona_list_exposes_no_private_details(client, settings):
    sister = get_persona_registry(settings).get("sister")
    sister.voice_reference_dir.mkdir(parents=True)
    # Another person's clip in the folder does not count as her voice.
    (sister.voice_reference_dir / "mother_ref_01.wav").write_bytes(_wav())
    app.dependency_overrides[deps.get_voice_settings] = lambda: settings
    try:
        response = client.get(f"{API}/personas")
        assert [p["has_reference_voice"] for p in response.json()] == [False, False]
        (sister.voice_reference_dir / "sister_ref_01.wav").write_bytes(_wav())
        response = client.get(f"{API}/personas")
    finally:
        app.dependency_overrides.clear()
    rows = {p["persona_id"]: p for p in response.json()}
    assert rows["sister"]["has_reference_voice"] and not rows["mother"]["has_reference_voice"]
    assert rows["mother"]["is_default"] and rows["mother"]["display_name"] == "Amma"
    for private in ("sister_ai", "mother_ai", "yaml", "voice_reference_dir", sister.curated_dir.name):
        assert private not in response.text


# --- Voice ------------------------------------------------------------------------------------


def test_synthesized_audio_is_stored_and_served_per_persona(client, settings):
    made = client.post(f"{API}/voice/synthesize", json={"text": "vanakkam", "persona_id": "sister"})
    body = made.json()
    assert body["persona_id"] == "sister"
    assert (settings_for_persona(settings, get_persona_registry(settings).get("sister")).voice_output_dir
            / f"{body['audio_id']}.wav").is_file()

    played = client.get(body["synthesized_audio_url"])
    assert played.status_code == 200
    assert played.headers["x-mother-ai-persona"] == "sister"
    assert played.headers["x-mother-ai-generated"] == "true"
    assert client.get(f"{API}/voice/audio/{body['audio_id']}").status_code == 404

    form = client.post(
        f"{API}/voice/synthesize",
        data={"text": "hello", "persona_id": "sister", "response_format": "wav"},
    )
    assert form.headers["x-mother-ai-persona"] == "sister"


def test_voice_chat_answers_from_the_requested_persona(client, settings):
    response = client.post(
        f"{API}/chat/voice",
        data={"persona_id": "sister"},
        files={"audio": ("q.wav", _wav(), "audio/wav")},
    )
    assert response.status_code == 200, response.text
    assert response.json()["persona_id"] == "sister"
    assert response.json()["responder_mode"] == "phase3_rag_llm"
    assert _manager(settings, "sister").mongo.count_chat_history() == 1
    assert _manager(settings, "mother").mongo.count_chat_history() == 0


def test_cloning_backend_only_ever_gets_the_personas_own_clip(client, settings, monkeypatch):
    sent: list[dict] = []
    synthesize = deps.create_tts_backend(settings).synthesize

    def _record(self, text, **kwargs):
        sent.append(kwargs)
        return synthesize(text, language=kwargs["language"])

    monkeypatch.setattr(ColabHTTPTTSBackend, "synthesize", _record)
    app.dependency_overrides[deps.get_tts_backend] = lambda: ColabHTTPTTSBackend("https://gpu.test")
    registry = get_persona_registry(settings)
    mother_dir = registry.get("mother").voice_reference_dir
    mother_dir.mkdir(parents=True)
    (mother_dir / "mother_ref_01.wav").write_bytes(_wav())
    try:
        # Without her clip the GPU server would fall back to whichever voice it has loaded.
        refused = client.post(f"{API}/voice/synthesize", json={"text": "hi", "persona_id": "sister"})
        assert refused.status_code == 400 and "No reference voice clip" in refused.json()["detail"]
        assert sent == []

        sister_dir = registry.get("sister").voice_reference_dir
        sister_dir.mkdir(parents=True)
        for number in ("02", "01"):
            (sister_dir / f"sister_ref_{number}.wav").write_bytes(_wav())
        for persona in ("sister", "mother"):
            made = client.post(f"{API}/voice/synthesize", json={"text": "hi", "persona_id": persona})
            assert made.status_code == 200, made.text
    finally:
        app.dependency_overrides.clear()
    assert [call["reference_audio_path"].name for call in sent] == [
        "sister_ref_01.wav",
        "mother_ref_01.wav",
    ]


def test_sister_persona_never_claims_to_be_her():
    config = load_personality_config(REPO_ROOT / "backend/app/intelligence/personas/sister.yaml")
    for question in ("Are you really my sister?", "are you my akka"):
        assert is_identity_question(question)
    assert not is_identity_question("What did my sister say about the trip?")
    for claim in ("I am your sister.", "நான் உங்க தங்கச்சி தான்."):
        result = validate_response(
            claim, language="en", personality=config, retrieved_results=[], use_rag=False
        )
        assert claim not in result.reply
    for notice in (config.ai_identity_notices.en, config.ai_identity_notices.ta, config.ai_identity_notices.ta_en):
        assert validate_response(
            notice, language="en", personality=config, retrieved_results=[], use_rag=False
        ).reply == notice


# --- Loader -----------------------------------------------------------------------------------


def test_loader_picks_the_personas_folder_and_refuses_the_other(settings, monkeypatch, capsys):
    monkeypatch.setattr(loader, "get_settings", lambda: settings)
    sister = get_persona_registry(settings).get("sister")
    sister.curated_dir.mkdir(parents=True)
    conversations, segments = _call("sister", "brother", FACTS["sister"])
    for name, rows in (("conversations", conversations), ("speaker_segments", segments)):
        (sister.curated_dir / f"{name}.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8"
        )
    seen: list[Settings] = []
    build = MemoryManager.from_settings
    monkeypatch.setattr(
        loader.MemoryManager,
        "from_settings",
        lambda cfg, **kwargs: seen.append(cfg) or build(cfg, **kwargs),
    )
    assert loader.main(["--persona", "sister", "--in-memory"])["segments"] == 2
    assert (seen[0].mongodb_db_name, seen[0].qdrant_collection) == ("sister_ai", "sister_ai_memories")

    for flags in (
        ["--curated-dir", str(sister.curated_dir)],
        ["--persona", "mother", "--mongodb-db", "sister_ai"],
        ["--persona", "sister", "--collection", "mother_ai_memories"],
    ):
        with pytest.raises(SystemExit):
            loader.main([*flags, "--in-memory"])
    assert "pass --persona" in capsys.readouterr().err
    assert len(seen) == 1


# --- Audio Validator --------------------------------------------------------------------------


@pytest.fixture()
def validator(tmp_path: Path, monkeypatch):
    path = REPO_ROOT / "tools/audio_validator/app.py"
    spec = importlib.util.spec_from_file_location("audio_validator_personas", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(module, "DEFAULT_INTERMEDIATE", tmp_path / "data/intermediate")
    for persona in ("mother", "sister"):
        folder = tmp_path / "data/intermediate/transcripts" / persona
        folder.mkdir(parents=True)
        row = {
            "segment_id": "s1", "source_file": "a.wav", "speaker_raw": "SPEAKER_00",
            "speaker": persona, "start": 0.0, "end": 5.0, "overlapping": False,
        }
        (folder / "batch_transcripts.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    return module


def test_validator_uses_sister_labels_and_only_her_files(validator, tmp_path: Path):
    transcripts = tmp_path / "data/intermediate/transcripts"
    options = validator.persona_options("sister")
    assert options["default_speakers"] == ["sister", "brother"]
    client = TestClient(validator.create_app(audio_dirs=[tmp_path], **options))
    overview = client.get("/api/overview").json()
    assert overview["speakers"] == ["sister", "brother"]
    assert overview["voice_speaker"] == "sister" and overview["queues"]["voice"]["todo"] == 1
    assert [d["path"] for d in overview["datasets"]] == [
        "data/intermediate/transcripts/sister/batch_transcripts.jsonl"
    ]
    other = {"path": "data/intermediate/transcripts/mother/batch_transcripts.jsonl"}
    assert client.post("/api/select-jsonl", json=other).status_code == 400

    # The persona follows from the file, and a contradiction is refused.
    sister_file = transcripts / "sister/batch_transcripts.jsonl"
    assert validator.persona_options(None, sister_file)["voice_speaker"] == "sister"
    with pytest.raises(ValueError, match="belongs to persona 'sister'"):
        validator.persona_options("mother", sister_file)
    mother = validator.persona_options(None)
    assert mother["default_speakers"] == ["mother", "son"]
    listed = TestClient(validator.create_app(audio_dirs=[tmp_path], **mother)).get("/api/overview").json()
    assert all("sister" not in d["path"] for d in listed["datasets"])
    assert validator.guess_speakers({"A": 280.0, "B": 160.0}, "sister", "brother")["B"]["speaker"] == "brother"
