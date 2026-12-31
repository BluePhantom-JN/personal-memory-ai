"""Phase 3 chat orchestrator tying RAG, personality, LLM, validator, and chat_history together."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from app.core.config import Settings, get_settings
from app.core.personas import DEFAULT_PERSONA_ID
from app.intelligence.llm import BaseLLMClient
from app.intelligence.personality import (
    PersonalityConfig,
    is_identity_question,
    load_personality_config,
    resolve_response_language,
)
from app.intelligence.prompt_builder import build_prompt
from app.intelligence.response_validator import (
    strip_citations,
    validate_companion_response,
    validate_response,
)
from app.memory.memory_manager import MemoryManager
from app.schemas.chat import (
    ChatHistoryRecord,
    ChatRequest,
    ChatResponse,
    ChatSource,
    ChatSourcesResponse,
)
from app.schemas.memory import MemorySearchResult, MemoryType, SearchFilters
from app.voice.chat_responder import BaseVoiceChatResponder, VoiceChatReply


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ChatService:
    """Orchestrates grounded Tamil/English/mixed conversations with citations."""

    def __init__(
        self,
        memory_manager: MemoryManager,
        llm_client: BaseLLMClient,
        *,
        personality: PersonalityConfig | None = None,
        default_top_k: int = 5,
        max_history_turns: int = 6,
        min_retrieval_confidence: float = 0.25,
        temperature: float = 0.2,
        max_tokens: int = 512,
        persona_id: str = DEFAULT_PERSONA_ID,
    ) -> None:
        self.memory_manager = memory_manager
        self.llm_client = llm_client
        self.personality = personality or load_personality_config()
        self.default_top_k = default_top_k
        self.max_history_turns = max_history_turns
        self.min_retrieval_confidence = min_retrieval_confidence
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.persona_id = persona_id

    def chat(
        self,
        request: ChatRequest,
        *,
        persist: bool = True,
    ) -> ChatResponse:
        """Execute a full Phase 3 chat turn and persist as `memory_type='generated'`."""
        if "persona_id" in request.model_fields_set and request.persona_id != self.persona_id:
            raise ValueError(
                f"Request for persona '{request.persona_id}' reached the '{self.persona_id}' chat service."
            )
        chat_id = f"chat_{uuid4().hex[:16]}"
        session_id = request.session_id or f"sess_{uuid4().hex[:12]}"
        detected_language = resolve_response_language(request.message, hint=request.language)
        created_at = _utc_now_iso()

        # Validate filters upfront so generated memories are never queried as factual memory
        effective_filters: SearchFilters | None = request.filters
        if effective_filters is not None and effective_filters.memory_type == MemoryType.GENERATED:
            raise ValueError("Generated memories cannot be queried as factual memory")

        if request.verified_only:
            if effective_filters is None:
                effective_filters = SearchFilters(verified_only=True)
            else:
                effective_filters = effective_filters.model_copy(
                    update={"verified_only": True}
                )

        # 1. Direct AI-identity disclosure shortcut: needs no history, retrieval, or LLM
        if is_identity_question(request.message):
            reply_text = self.personality.ai_identity_notices.for_language(detected_language)
            provider_name = self.llm_client.provider_name
            model_name = self.llm_client.model_name
            latency_ms = 0.0
            record = ChatHistoryRecord(
                chat_id=chat_id,
                persona_id=self.persona_id,
                session_id=session_id,
                user_message=request.message,
                assistant_reply=reply_text,
                detected_language=detected_language,
                used_rag=request.use_rag,
                grounded=True,
                abstained=False,
                confidence=0.0,
                sources=[],
                validation_flags=["identity_disclosure"],
                provider=provider_name,
                model=model_name,
                latency_ms=latency_ms,
                memory_type="generated",
                ai_generated=True,
                ai_generated_label="AI-generated",
                created_at=created_at,
            )
            if persist:
                self.memory_manager.mongo.save_chat_record(record)
            return ChatResponse(
                chat_id=chat_id,
                persona_id=self.persona_id,
                session_id=session_id,
                message=request.message,
                reply=reply_text,
                detected_language=detected_language,
                used_rag=request.use_rag,
                grounded=True,
                abstained=False,
                confidence=0.0,
                sources=[],
                validation_flags=["identity_disclosure"],
                provider=provider_name,
                model=model_name,
                latency_ms=latency_ms,
                memory_type="generated",
                ai_generated=True,
                ai_generated_label="AI-generated",
                created_at=created_at,
            )

        # 2. Load bounded recent conversation turns from MongoDB chat_history
        history_records = (
            self.memory_manager.mongo.get_chat_history(
                session_id, limit=self.max_history_turns
            )
            if self.max_history_turns > 0
            else []
        )

        # 3. Retrieve verified memories via Phase 2 Hybrid RAG (unless Experiment 1 no-RAG mode)
        retrieved_results: list[MemorySearchResult] = []
        search_relevant = False
        if request.use_rag:
            top_k = request.top_k if request.top_k is not None else self.default_top_k
            search_response = self.memory_manager.search_memories(
                query=request.message,
                top_k=top_k,
                mode="hybrid",
                filters=effective_filters,
            )
            retrieved_results = list(search_response.results)
            search_relevant = search_response.relevant

        # 4. Load evidence-backed personality observations if enabled
        observations: list[dict[str, Any]] = []
        if request.include_observations:
            observations = self.memory_manager.mongo.list_personality_observations(
                limit=10
            )

        # Companion mode talks as the persona. The offline fallback can only quote evidence, and
        # no-RAG requests are Experiment 1, so both keep the recall behaviour.
        companion = (
            self.personality.style.conversation_mode == "companion"
            and request.use_rag
            and self.llm_client.provider_name != "local_fallback"
        )
        if not companion and not search_relevant:
            # Weak matches are useful only as style examples, which recall mode does not use
            retrieved_results = []
        best_match = max(
            (r.confidence for r in retrieved_results if r.memory_type != MemoryType.GENERATED),
            default=0.0,
        )

        memories_relevant = search_relevant and best_match >= self.min_retrieval_confidence

        # 5. Build 4-block grounded prompt
        prompt = build_prompt(
            request.message,
            language=detected_language,
            personality=self.personality,
            retrieved_results=retrieved_results,
            history_records=history_records,
            observations=observations,
            use_rag=request.use_rag,
            max_history_turns=self.max_history_turns,
            companion=companion,
            memories_relevant=memories_relevant,
        )

        # 6. Call pluggable LLM provider
        # Note: in recall mode, when no memory qualifies, response_validator abstains whatever the LLM says,
        # so skip the call (cost, latency, and hallucination risk).
        top_confidence = max((item.confidence for item in prompt.eligible_results), default=0.0)
        if request.use_rag and not companion and (
            not prompt.eligible_results or top_confidence < self.min_retrieval_confidence
        ):
            raw_reply = ""
            provider_name = self.llm_client.provider_name
            model_name = self.llm_client.model_name
            latency_ms = 0.0
        else:
            generation = self.llm_client.generate(
                prompt.messages,
                language=detected_language,
                temperature=(
                    self.personality.style.temperature
                    if companion and self.personality.style.temperature is not None
                    else self.temperature
                ),
                max_tokens=self.max_tokens,
                context_hint={"use_rag": request.use_rag},
            )
            raw_reply = generation.text
            provider_name = generation.provider
            model_name = generation.model
            latency_ms = generation.latency_ms

        # 7. Validate grounding, citations, abstention, and AI-disclosure safeguards
        if companion:
            validated = validate_companion_response(
                raw_reply,
                language=detected_language,
                personality=self.personality,
                # Weak matches only showed the model how the persona talks; they prove nothing
                retrieved_results=retrieved_results if memories_relevant else [],
            )
        else:
            validated = validate_response(
                raw_reply,
                language=detected_language,
                personality=self.personality,
                retrieved_results=retrieved_results,
                use_rag=request.use_rag,
                min_retrieval_confidence=self.min_retrieval_confidence,
            )

        # 8. Persist turn in MongoDB `chat_history` ALWAYS marked memory_type='generated'
        record = ChatHistoryRecord(
            chat_id=chat_id,
            persona_id=self.persona_id,
            session_id=session_id,
            user_message=request.message,
            assistant_reply=validated.reply,
            detected_language=detected_language,
            used_rag=request.use_rag,
            grounded=validated.grounded,
            abstained=validated.abstained,
            confidence=validated.confidence,
            sources=validated.sources,
            validation_flags=validated.validation_flags,
            provider=provider_name,
            model=model_name,
            latency_ms=latency_ms,
            memory_type="generated",
            ai_generated=True,
            ai_generated_label="AI-generated",
            created_at=created_at,
        )
        if persist:
            self.memory_manager.mongo.save_chat_record(record)

        return ChatResponse(
            chat_id=chat_id,
            persona_id=self.persona_id,
            session_id=session_id,
            message=request.message,
            reply=validated.reply,
            detected_language=detected_language,
            used_rag=request.use_rag,
            grounded=validated.grounded,
            abstained=validated.abstained,
            confidence=validated.confidence,
            sources=validated.sources,
            validation_flags=validated.validation_flags,
            provider=provider_name,
            model=model_name,
            latency_ms=latency_ms,
            memory_type="generated",
            ai_generated=True,
            ai_generated_label="AI-generated",
            created_at=created_at,
        )

    def get_chat_sources(self, chat_id: str) -> ChatSourcesResponse | None:
        """Return stored provenance and metadata for a prior chat turn."""
        doc = self.memory_manager.mongo.get_chat_record(chat_id)
        if doc is None:
            return None

        sources = [ChatSource.model_validate(item) for item in (doc.get("sources") or [])]
        return ChatSourcesResponse(
            chat_id=str(doc["chat_id"]),
            persona_id=self.persona_id,
            session_id=str(doc["session_id"]),
            reply=str(doc["assistant_reply"]),
            detected_language=str(doc.get("detected_language") or "unknown"),
            used_rag=bool(doc.get("used_rag", True)),
            grounded=bool(doc.get("grounded", False)),
            abstained=bool(doc.get("abstained", False)),
            sources=sources,
            validation_flags=list(doc.get("validation_flags") or []),
            provider=str(doc.get("provider") or "unknown"),
            model=str(doc.get("model") or "unknown"),
            memory_type="generated",
            ai_generated=True,
            ai_generated_label="AI-generated",
            created_at=str(doc.get("created_at") or ""),
        )


def build_chat_service(
    memory_manager: MemoryManager,
    llm_client: BaseLLMClient,
    settings: Settings | None = None,
    persona_id: str = DEFAULT_PERSONA_ID,
) -> ChatService:
    """Construct a ChatService using application Settings."""
    cfg = settings or get_settings()
    personality = load_personality_config(
        cfg.personality_config_path,
        user_name=cfg.user_name,
        user_name_tamil=cfg.user_name_tamil,
    )
    return ChatService(
        memory_manager=memory_manager,
        llm_client=llm_client,
        personality=personality,
        default_top_k=cfg.chat_default_top_k,
        max_history_turns=cfg.chat_max_history_turns,
        min_retrieval_confidence=cfg.chat_min_retrieval_confidence,
        temperature=cfg.llm_temperature,
        max_tokens=cfg.llm_max_tokens,
        persona_id=persona_id,
    )


class Phase3VoiceChatResponder(BaseVoiceChatResponder):
    """Adapter wiring Phase 3 RAG + LLM `ChatService` into Phase 4 `/chat/voice`."""

    def __init__(
        self,
        chat_service: ChatService,
        *,
        session_id: str | None = None,
        use_rag: bool = True,
    ) -> None:
        self.chat_service = chat_service
        self.session_id = session_id
        self.use_rag = use_rag

    def respond(self, transcript: str, detected_language: str) -> VoiceChatReply:
        lang = (detected_language or "auto").strip().lower()
        if lang not in {"ta", "en", "ta-en"}:
            lang = "auto"

        response = self.chat_service.chat(
            ChatRequest(
                message=transcript,
                persona_id=self.chat_service.persona_id,
                session_id=self.session_id,
                language=lang,  # type: ignore[arg-type]
                use_rag=self.use_rag,
            )
        )
        return VoiceChatReply(
            reply_text=strip_citations(response.reply),  # spoken aloud; IDs stay in `sources`
            language=response.detected_language,
            sources=[src.model_dump(mode="json") for src in response.sources],
            responder_mode="phase3_rag_llm",
            memory_type="generated",
            ai_generated=True,
            ai_generated_label="AI-generated",
        )
