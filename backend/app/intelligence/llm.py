"""Pluggable LLM client interface for Mother AI (Phase 3)."""

from __future__ import annotations

from abc import ABC, abstractmethod
import re
import time
from typing import Any, Literal, Mapping, Sequence

import httpx
from pydantic import BaseModel, Field

from app.core.config import Settings, get_settings
from app.intelligence.personality import (
    PersonalityConfig,
    is_identity_question,
    load_personality_config,
    resolve_response_language,
)

_SUPPORTED_PROVIDERS = {
    "auto",
    "openai_compatible",
    "colab_http",
    "ollama",
    "local_fallback",
}
_DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434/v1"
_RETRYABLE_STATUS_CODES = {429, 502, 503, 504}
_MAX_RETRY_WAIT_SECONDS = 10.0
_LOCAL_FALLBACK_MODEL = "extractive-grounded-v1"
_MEMORY_LINE_RE = re.compile(
    r"^\[(?P<conv>[^|\]]+)\s*\|\s*(?P<seg>[^|\]]+)\s*\|(?P<meta>[^\]]*)\]\s*(?P<text>.+)$"
)
_NO_MEMORIES_MARKER = "NO_VERIFIED_MEMORIES_FOUND"


class LLMError(RuntimeError):
    """Base error for Phase 3 LLM client operations."""


class LLMConfigurationError(LLMError):
    """Raised when an invalid or unsupported LLM provider/configuration is requested."""


class LLMUnavailableError(LLMError):
    """Raised when a configured LLM endpoint is missing credentials/URL or unreachable."""


class LLMMessage(BaseModel):
    """Single chat message passed to an LLM provider."""

    role: Literal["system", "user", "assistant"]
    content: str


class LLMGenerationResult(BaseModel):
    """Structured output returned by any LLM client backend."""

    text: str
    provider: str
    model: str
    latency_ms: float = 0.0
    usage: dict[str, int] = Field(default_factory=dict)
    raw_metadata: dict[str, Any] = Field(default_factory=dict)


class BaseLLMClient(ABC):
    """Abstract interface decoupling Mother AI from specific LLM hosts/models."""

    provider_name: str
    model_name: str

    @abstractmethod
    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        language: str = "en",
        temperature: float | None = None,
        max_tokens: int | None = None,
        context_hint: Mapping[str, Any] | None = None,
    ) -> LLMGenerationResult:
        """Generate an assistant completion from structured prompt messages."""


def _normalize_chat_completions_url(base_url: str) -> str:
    cleaned = base_url.strip().rstrip("/")
    if not cleaned:
        raise LLMUnavailableError("LLM_BASE_URL is empty.")
    if cleaned.endswith("/chat/completions"):
        return cleaned
    return f"{cleaned}/chat/completions"


def _retry_wait_seconds(resp: httpx.Response, attempt: int) -> float | None:
    """Seconds to wait before retrying, or None when the server asks for too long a wait."""
    try:
        wait = float(resp.headers.get("retry-after", ""))
    except ValueError:
        wait = float(2**attempt)
    return max(0.0, wait) if wait <= _MAX_RETRY_WAIT_SECONDS else None


def _strip_reasoning(text: str) -> str:
    """Drop `<think>` reasoning that Qwen-style models put before the answer."""
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[1]
    elif text.lstrip().startswith("<think>"):
        return ""  # cut off by max_tokens while still reasoning
    return text.strip()


def _merge_leading_system_messages(messages: Sequence[LLMMessage]) -> list[LLMMessage]:
    """Join the leading system blocks: many chat templates accept only one system message."""
    split = 0
    while split < len(messages) and messages[split].role == "system":
        split += 1
    if split < 2:
        return list(messages)
    merged = LLMMessage(role="system", content="\n\n".join(m.content for m in messages[:split]))
    return [merged, *messages[split:]]


class OpenAICompatibleLLMClient(BaseLLMClient):
    """Calls any OpenAI-compatible `/chat/completions` endpoint (hosted API, Ollama, vLLM, Colab tunnel)."""

    def __init__(
        self,
        *,
        base_url: str | None,
        model: str,
        api_key: str | None = None,
        provider_name: str = "openai_compatible",
        timeout_seconds: float = 60.0,
        default_temperature: float = 0.2,
        default_max_tokens: int = 512,
        max_retries: int = 2,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.provider_name = provider_name
        self.base_url = (base_url or "").strip()
        self.model_name = (model or "").strip()
        self.api_key = (api_key or "").strip() or None
        self.timeout_seconds = timeout_seconds
        self.default_temperature = default_temperature
        self.default_max_tokens = default_max_tokens
        self.max_retries = max(0, int(max_retries))
        self._http_client = http_client

    def _post(
        self, endpoint: str, payload: dict[str, Any], headers: dict[str, str]
    ) -> httpx.Response:
        if self._http_client is not None:
            return self._http_client.post(
                endpoint, json=payload, headers=headers, timeout=self.timeout_seconds
            )
        with httpx.Client(timeout=self.timeout_seconds) as client:
            return client.post(endpoint, json=payload, headers=headers)

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        language: str = "en",
        temperature: float | None = None,
        max_tokens: int | None = None,
        context_hint: Mapping[str, Any] | None = None,
    ) -> LLMGenerationResult:
        del language, context_hint
        if not self.base_url:
            raise LLMUnavailableError(
                f"LLM provider '{self.provider_name}' requires LLM_BASE_URL to be configured."
            )
        if not self.model_name:
            raise LLMUnavailableError(
                f"LLM provider '{self.provider_name}' requires LLM_MODEL to be configured."
            )

        endpoint = _normalize_chat_completions_url(self.base_url)
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [msg.model_dump() for msg in _merge_leading_system_messages(messages)],
            "temperature": (
                self.default_temperature if temperature is None else float(temperature)
            ),
            "max_tokens": (
                self.default_max_tokens if max_tokens is None else int(max_tokens)
            ),
        }

        t0 = time.perf_counter()
        try:
            resp = self._post(endpoint, payload, headers)
            for attempt in range(self.max_retries):
                if resp.status_code not in _RETRYABLE_STATUS_CODES:
                    break
                wait = _retry_wait_seconds(resp, attempt)
                if wait is None:
                    break
                time.sleep(wait)
                resp = self._post(endpoint, payload, headers)
        except (httpx.HTTPError, httpx.InvalidURL) as exc:
            raise LLMUnavailableError(
                f"LLM endpoint '{endpoint}' unreachable: {exc}"
            ) from exc

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if resp.status_code >= 400:
            detail = resp.text[:300].strip()
            raise LLMUnavailableError(
                f"LLM endpoint '{endpoint}' returned HTTP {resp.status_code}: {detail}"
            )

        try:
            data = resp.json()
        except ValueError as exc:
            raise LLMUnavailableError(
                f"LLM endpoint '{endpoint}' returned invalid JSON."
            ) from exc

        choices = data.get("choices") if isinstance(data, Mapping) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], Mapping):
            raise LLMUnavailableError(
                f"LLM endpoint '{endpoint}' returned no choices."
            )

        message_obj = choices[0].get("message")
        content = message_obj.get("content") if isinstance(message_obj, Mapping) else None
        if isinstance(content, list):
            text = "".join(
                str(part.get("text") or "")
                for part in content
                if isinstance(part, Mapping)
            ).strip()
        else:
            text = str(content or "").strip()
        text = _strip_reasoning(text)

        usage_raw = data.get("usage")
        if not isinstance(usage_raw, Mapping):
            usage_raw = {}
        usage: dict[str, int] = {}
        for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
            val = usage_raw.get(key)
            if isinstance(val, int):
                usage[key] = val

        return LLMGenerationResult(
            text=text,
            provider=self.provider_name,
            model=str(data.get("model") or self.model_name),
            latency_ms=latency_ms,
            usage=usage,
            raw_metadata={"finish_reason": choices[0].get("finish_reason")},
        )


def _extract_memory_lines(messages: Sequence[LLMMessage]) -> list[dict[str, str]]:
    """Parse structured memory lines emitted by `prompt_builder.py`."""
    entries: list[dict[str, str]] = []
    for msg in messages:
        if msg.role != "system":
            continue
        if _NO_MEMORIES_MARKER in msg.content:
            return []
        for raw_line in msg.content.splitlines():
            match = _MEMORY_LINE_RE.match(raw_line.strip())
            if match:
                entries.append(
                    {
                        "conversation_id": match.group("conv").strip(),
                        "segment_id": match.group("seg").strip(),
                        "text": match.group("text").strip(),
                    }
                )
    return entries


class LocalFallbackLLMClient(BaseLLMClient):
    """Deterministic CPU-only grounded responder for offline dev, CI, and baseline eval.

    Never invents personal memories or claims consciousness; explicitly identifies
    itself as `provider="local_fallback"`.
    """

    provider_name = "local_fallback"
    model_name = _LOCAL_FALLBACK_MODEL

    def __init__(self, personality: PersonalityConfig | None = None) -> None:
        self.personality = personality or load_personality_config()

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        language: str = "en",
        temperature: float | None = None,
        max_tokens: int | None = None,
        context_hint: Mapping[str, Any] | None = None,
    ) -> LLMGenerationResult:
        del temperature, max_tokens
        t0 = time.perf_counter()

        user_text = ""
        for msg in reversed(messages):
            if msg.role == "user":
                user_text = msg.content.strip()
                break

        lang = (
            language
            if language in {"ta", "en", "ta-en"}
            else resolve_response_language(user_text)
        )
        use_rag = bool((context_hint or {}).get("use_rag", True))

        if is_identity_question(user_text):
            reply = self.personality.ai_identity_notices.for_language(lang)
            return LLMGenerationResult(
                text=reply,
                provider=self.provider_name,
                model=self.model_name,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                raw_metadata={"mode": "identity_disclosure"},
            )

        if not use_rag:
            if lang == "ta":
                reply = (
                    "நினைவகத் தேடல் (RAG) இல்லாமல் என்னால் தனிப்பட்ட பதிவு செய்யப்பட்ட உரையாடல்களை "
                    "சரிபார்க்க முடியாது. நான் AI உதவியாளர்; இல்லாத நினைவுகளை உருவாக்க மாட்டேன்."
                )
            elif lang == "ta-en":
                reply = (
                    "RAG memory lookup இல்லாமல் personal recorded conversations-ஐ verify பண்ண முடியாது. "
                    "நான் AI assistant; இல்லாத memories-ஐ invent பண்ண மாட்டேன்."
                )
            else:
                reply = (
                    "Without memory retrieval enabled, I cannot verify any recorded personal "
                    "conversation. I am an AI assistant and will not invent memories."
                )
            return LLMGenerationResult(
                text=reply,
                provider=self.provider_name,
                model=self.model_name,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                raw_metadata={"mode": "no_rag_honest"},
            )

        memories = _extract_memory_lines(messages)
        if not memories:
            reply = self.personality.abstention_messages.for_language(lang)
            return LLMGenerationResult(
                text=reply,
                provider=self.provider_name,
                model=self.model_name,
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                raw_metadata={"mode": "abstention"},
            )

        top = memories[:2]
        snippets = [
            f'"{item["text"]}" [{item["conversation_id"]} | {item["segment_id"]}]'
            for item in top
        ]
        joined = "; ".join(snippets)

        if lang == "ta":
            reply = f"பதிவு செய்யப்பட்ட உரையாடல்களில் இதைப் பார்த்தேன்: {joined}."
        elif lang == "ta-en":
            reply = f"Recorded conversations-ல இதை பார்க்க முடிந்தது: {joined}."
        else:
            reply = f"From recorded conversations, I found: {joined}."

        return LLMGenerationResult(
            text=reply,
            provider=self.provider_name,
            model=self.model_name,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            raw_metadata={"mode": "extractive_grounded", "cited_count": len(top)},
        )


def _normalize_provider_name(raw_provider: str | None) -> str:
    value = (raw_provider or "auto").strip().lower()
    if not value or value == "local_or_api":
        return "auto"
    if value not in _SUPPORTED_PROVIDERS:
        raise LLMConfigurationError(
            f"Unsupported LLM provider {raw_provider!r}; expected one of {sorted(_SUPPORTED_PROVIDERS)}."
        )
    return value


def create_llm_client(
    settings: Settings | None = None,
    *,
    override: str | None = None,
    model_override: str | None = None,
    base_url_override: str | None = None,
    api_key_override: str | None = None,
    personality: PersonalityConfig | None = None,
    http_client: httpx.Client | None = None,
) -> BaseLLMClient:
    """Create the configured Phase 3 LLM client.

    Explicit remote providers (`openai_compatible`, `colab_http`, `ollama`) never
    silently fall back to `local_fallback`.
    """
    cfg = settings or get_settings()
    provider = _normalize_provider_name(override if override is not None else cfg.llm_provider)
    model = (model_override if model_override is not None else cfg.llm_model).strip()
    base_url = (
        base_url_override
        if base_url_override is not None
        else (cfg.llm_base_url or "")
    ).strip()
    api_key = (
        api_key_override
        if api_key_override is not None
        else cfg.llm_api_key
    )

    if provider == "local_fallback":
        return LocalFallbackLLMClient(personality=personality)

    if provider == "auto":
        if base_url:
            return OpenAICompatibleLLMClient(
                base_url=base_url,
                model=model,
                api_key=api_key,
                provider_name="openai_compatible",
                timeout_seconds=cfg.llm_timeout_seconds,
                default_temperature=cfg.llm_temperature,
                default_max_tokens=cfg.llm_max_tokens,
                max_retries=cfg.llm_max_retries,
                http_client=http_client,
            )
        return LocalFallbackLLMClient(personality=personality)

    if provider == "ollama":
        return OpenAICompatibleLLMClient(
            base_url=base_url or _DEFAULT_OLLAMA_BASE_URL,
            model=model,
            api_key=api_key,
            provider_name="ollama",
            timeout_seconds=cfg.llm_timeout_seconds,
            default_temperature=cfg.llm_temperature,
            default_max_tokens=cfg.llm_max_tokens,
            max_retries=cfg.llm_max_retries,
            http_client=http_client,
        )

    return OpenAICompatibleLLMClient(
        base_url=base_url,
        model=model,
        api_key=api_key,
        provider_name=provider,
        timeout_seconds=cfg.llm_timeout_seconds,
        default_temperature=cfg.llm_temperature,
        default_max_tokens=cfg.llm_max_tokens,
        max_retries=cfg.llm_max_retries,
        http_client=http_client,
    )
