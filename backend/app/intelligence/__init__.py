"""Phase 3 LLM, personality configuration, prompt builder, and response validator."""

from app.intelligence.chat_service import (
    ChatService,
    Phase3VoiceChatResponder,
    build_chat_service,
)
from app.intelligence.llm import (
    BaseLLMClient,
    LLMConfigurationError,
    LLMError,
    LLMGenerationResult,
    LLMMessage,
    LLMUnavailableError,
    LocalFallbackLLMClient,
    OpenAICompatibleLLMClient,
    create_llm_client,
)
from app.intelligence.personality import (
    DEFAULT_PERSONALITY_PATH,
    PersonalityConfig,
    format_personality_block,
    is_identity_question,
    load_personality_config,
    resolve_response_language,
)
from app.intelligence.prompt_builder import BuiltPrompt, build_prompt
from app.intelligence.response_validator import (
    ValidationResult,
    extract_chat_sources,
    validate_response,
)

__all__ = [
    "BaseLLMClient",
    "BuiltPrompt",
    "ChatService",
    "DEFAULT_PERSONALITY_PATH",
    "LLMConfigurationError",
    "LLMError",
    "LLMGenerationResult",
    "LLMMessage",
    "LLMUnavailableError",
    "LocalFallbackLLMClient",
    "OpenAICompatibleLLMClient",
    "PersonalityConfig",
    "Phase3VoiceChatResponder",
    "ValidationResult",
    "build_chat_service",
    "build_prompt",
    "create_llm_client",
    "extract_chat_sources",
    "format_personality_block",
    "is_identity_question",
    "load_personality_config",
    "resolve_response_language",
    "validate_response",
]
