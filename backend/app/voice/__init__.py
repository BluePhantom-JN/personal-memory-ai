"""Mother AI Phase 4 voice intelligence package (ASR, TTS, responder, evaluator)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.voice.asr import (
        BaseASRBackend,
        ColabHTTPASRBackend,
        FasterWhisperASRBackend,
        LocalFallbackASRBackend,
        TranscriptionResult,
        create_asr_backend,
    )
    from app.voice.audio_utils import (
        SUPPORTED_AUDIO_EXTENSIONS,
        AudioFormatError,
        AudioValidationError,
        UploadTooLargeError,
        VoiceBackendUnavailableError,
        assert_safe_output_path,
        inspect_wav_bytes,
        normalize_audio_to_wav_bytes,
        read_bounded_bytes,
        read_file_bounded,
        read_upload_bounded,
        synthesize_local_speech_wav,
    )
    from app.voice.chat_responder import (
        BaseVoiceChatResponder,
        PlaceholderPhase3Responder,
        VoiceChatReply,
    )
    from app.voice.tts import (
        BaseTTSBackend,
        ColabHTTPTTSBackend,
        LocalFallbackTTSBackend,
        SynthesisResult,
        create_tts_backend,
        save_synthesized_audio,
    )
    from app.voice.voice_evaluator import (
        BENCHMARK_SENTENCES,
        EVALUATION_DIMENSIONS,
        evaluate_tts_benchmark,
        measure_mother_voice_dataset,
    )

_EXPORTS: dict[str, tuple[str, str]] = {
    "BaseASRBackend": ("app.voice.asr", "BaseASRBackend"),
    "ColabHTTPASRBackend": ("app.voice.asr", "ColabHTTPASRBackend"),
    "FasterWhisperASRBackend": ("app.voice.asr", "FasterWhisperASRBackend"),
    "LocalFallbackASRBackend": ("app.voice.asr", "LocalFallbackASRBackend"),
    "TranscriptionResult": ("app.voice.asr", "TranscriptionResult"),
    "create_asr_backend": ("app.voice.asr", "create_asr_backend"),
    "SUPPORTED_AUDIO_EXTENSIONS": ("app.voice.audio_utils", "SUPPORTED_AUDIO_EXTENSIONS"),
    "AudioFormatError": ("app.voice.audio_utils", "AudioFormatError"),
    "AudioValidationError": ("app.voice.audio_utils", "AudioValidationError"),
    "UploadTooLargeError": ("app.voice.audio_utils", "UploadTooLargeError"),
    "VoiceBackendUnavailableError": ("app.voice.audio_utils", "VoiceBackendUnavailableError"),
    "assert_safe_output_path": ("app.voice.audio_utils", "assert_safe_output_path"),
    "inspect_wav_bytes": ("app.voice.audio_utils", "inspect_wav_bytes"),
    "normalize_audio_to_wav_bytes": ("app.voice.audio_utils", "normalize_audio_to_wav_bytes"),
    "read_bounded_bytes": ("app.voice.audio_utils", "read_bounded_bytes"),
    "read_file_bounded": ("app.voice.audio_utils", "read_file_bounded"),
    "read_upload_bounded": ("app.voice.audio_utils", "read_upload_bounded"),
    "synthesize_local_speech_wav": ("app.voice.audio_utils", "synthesize_local_speech_wav"),
    "BaseVoiceChatResponder": ("app.voice.chat_responder", "BaseVoiceChatResponder"),
    "PlaceholderPhase3Responder": ("app.voice.chat_responder", "PlaceholderPhase3Responder"),
    "VoiceChatReply": ("app.voice.chat_responder", "VoiceChatReply"),
    "BaseTTSBackend": ("app.voice.tts", "BaseTTSBackend"),
    "ColabHTTPTTSBackend": ("app.voice.tts", "ColabHTTPTTSBackend"),
    "LocalFallbackTTSBackend": ("app.voice.tts", "LocalFallbackTTSBackend"),
    "SynthesisResult": ("app.voice.tts", "SynthesisResult"),
    "create_tts_backend": ("app.voice.tts", "create_tts_backend"),
    "save_synthesized_audio": ("app.voice.tts", "save_synthesized_audio"),
    "BENCHMARK_SENTENCES": ("app.voice.voice_evaluator", "BENCHMARK_SENTENCES"),
    "EVALUATION_DIMENSIONS": ("app.voice.voice_evaluator", "EVALUATION_DIMENSIONS"),
    "evaluate_tts_benchmark": ("app.voice.voice_evaluator", "evaluate_tts_benchmark"),
    "measure_mother_voice_dataset": ("app.voice.voice_evaluator", "measure_mother_voice_dataset"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        module_name, attr_name = _EXPORTS[name]
        module = importlib.import_module(module_name)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
