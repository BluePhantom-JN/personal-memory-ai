"""Application settings loaded from environment variables / .env."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Mother AI"
    app_env: str = "development"
    api_v1_prefix: str = "/api/v1"
    log_level: str = "INFO"

    # Data directories
    data_dir: Path = Path("./data")
    raw_audio_dir: Path = Path("./data/raw/audio")
    raw_text_dir: Path = Path("./data/raw/text")
    intermediate_dir: Path = Path("./data/intermediate")
    curated_dir: Path = Path("./data/curated")
    evaluation_dir: Path = Path("./data/evaluation")

    # Local databases
    mongodb_uri: str = "mongodb://127.0.0.1:27017"
    mongodb_db_name: str = "mother_ai"
    mongodb_server_selection_timeout_ms: int = 2000
    qdrant_url: str = "http://127.0.0.1:6333"
    qdrant_collection: str = "mother_ai_memories"
    qdrant_timeout_seconds: float = 5.0
    qdrant_dense_vector_name: str = "dense"
    qdrant_sparse_vector_name: str = "sparse"

    # Embeddings & hybrid retrieval (Phase 2)
    embedding_model: str = "BAAI/bge-m3"
    embedding_backend: str = "auto"  # "auto" | "bge_m3" | "local_fallback"
    embedding_dense_dim: int = 1024
    embedding_use_fp16: bool = False
    chunk_min_turns: int = 3
    chunk_max_turns: int = 8
    chunk_overlap_turns: int = 2
    retrieval_default_top_k: int = 5
    retrieval_rrf_prefetch_limit: int = 20
    retrieval_min_dense_score: float = 0.25
    retrieval_min_sparse_score: float = 0.15
    retrieval_min_hybrid_score: float = 0.0
    # A search counts as relevant when any result reaches one of these. 0 turns the check off:
    # the right values depend on the embedding model.
    retrieval_relevant_dense_score: float = 0.0
    retrieval_relevant_sparse_score: float = 0.0
    retrieval_convert_tanglish: bool = True

    # Personas (mother, sister): each has its own database, collection, personality, and voice
    personas_config_path: Path = Path("./backend/app/core/personas.yaml")
    default_persona_id: str = "mother"

    # Ingestion defaults (2-speaker calls: mother + son)
    default_num_speakers: int = 2
    audio_target_sample_rate: int = 16000
    audio_target_channels: int = 1

    # Voice intelligence (Phase 4)
    voice_output_dir: Path = Path("./data/intermediate/voice_outputs")
    voice_asr_backend: str = "auto"  # "auto" | "faster_whisper" | "colab_http" | "local_fallback"
    voice_asr_model_size: str = "medium"
    voice_asr_colab_url: str | None = None
    voice_asr_timeout_seconds: float = 60.0
    voice_tts_backend: str = "auto"  # "auto" | "colab_http" | "indicf5" | "indic_speak" | "local_fallback"
    voice_tts_model: str = "indicf5"
    voice_tts_colab_url: str | None = None
    voice_tts_default_sample_rate: int = 16000
    voice_tts_timeout_seconds: float = 60.0
    voice_max_upload_bytes: int = 26214400  # 25 MB
    voice_default_reference_audio: Path | None = None
    voice_reference_clips: dict[str, str] = {}  # persona_id -> clip name in its voice_reference_dir
    voice_chat_responder: str = "placeholder"  # "placeholder" | "phase3"

    # LLM & personality engine (Phase 3)
    llm_provider: str = "auto"  # "auto" | "openai_compatible" | "ollama" | "colab_http" | "local_fallback"
    llm_model: str = ""
    llm_base_url: str | None = None
    llm_api_key: str | None = None
    llm_timeout_seconds: float = 60.0
    llm_temperature: float = 0.2
    llm_max_tokens: int = 512
    llm_max_retries: int = 2  # extra attempts after HTTP 429/502/503/504
    personality_config_path: Path = Path("./backend/app/intelligence/personality.yaml")
    user_name: str = ""  # fills {user_name} in persona speech habits; keep real names in .env
    user_name_tamil: str = ""  # fills {user_name_tamil}: the same name in Tamil script
    chat_default_top_k: int = 5
    chat_max_history_turns: int = 6
    chat_min_retrieval_confidence: float = 0.25


@lru_cache
def get_settings() -> Settings:
    return Settings()
