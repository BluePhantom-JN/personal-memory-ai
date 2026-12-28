"""Optional standalone local HTTP server for AI4Bharat IndicF5 (CPU or CUDA).

Exposes the same `/health` and `/synthesize` contract as `notebooks/03_tts_voice_evaluation.ipynb`
so the main backend's `ColabHTTPTTSBackend` can talk to it via:

    VOICE_TTS_COLAB_URL=http://127.0.0.1:8020/synthesize
    VOICE_TTS_TIMEOUT_SECONDS=180

Run inside a separate Python 3.10 virtual environment because IndicF5 pins
`transformers==4.49.0` and `numpy==1.26.4`, which conflict with the main backend `.venv`.
See `tools/indicf5_local/README.md` for full setup and usage steps.

Strictly binds to loopback (`127.0.0.1` / `localhost` / `::1`) for single-user privacy.
"""

from __future__ import annotations

import argparse
import io
import ipaddress
import os
from pathlib import Path
import tempfile
import threading
from typing import Any, Protocol
import wave

from fastapi import FastAPI, File, Form, Response, UploadFile

ALLOWED_MODELS = frozenset({"indicf5", "indicf5_local"})
EXCLUDED_MODELS = (
    "XTTS-v2 (excluded: does not support Tamil)",
    "Indic-Speak (excluded: preset speakers only, no voice cloning)",
)
DEFAULT_MODEL_ID = "ai4bharat/IndicF5"
DEFAULT_SAMPLE_RATE = 24000
DEFAULT_ATTEMPTS = 3
DEFAULT_MAX_UPLOAD_BYTES = 26_214_400  # 25 MB, matches backend Settings.voice_max_upload_bytes
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8020


class IndicF5LoadError(RuntimeError):
    """Raised when IndicF5 dependencies, token, or model weights cannot be loaded."""


class IndicF5NoAudioError(RuntimeError):
    """Raised when IndicF5 ran but returned empty or silent audio across all attempts."""


class SynthesisEngine(Protocol):
    """Minimal protocol implemented by the real IndicF5 engine and test fakes."""

    device: str
    model_id: str
    sample_rate: int

    @property
    def is_loaded(self) -> bool: ...

    def load(self) -> None: ...

    def synthesize(
        self,
        text: str,
        ref_wav_bytes: bytes,
        ref_text: str,
        *,
        language: str = "auto",
    ) -> bytes: ...


def validate_loopback_host(host: str) -> str:
    """Allow only loopback addresses to preserve single-user local privacy."""
    cleaned = (host or "").strip()
    if cleaned.lower() == "localhost":
        return cleaned
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Refusing to bind to non-loopback host {host!r}; use 127.0.0.1, ::1, or localhost."
        ) from exc
    if not addr.is_loopback:
        raise ValueError(
            f"Refusing to bind to non-loopback host {host!r}; use 127.0.0.1, ::1, or localhost."
        )
    return cleaned


def resolve_device(requested: str = "auto") -> str:
    """Resolve 'auto', 'cpu', or 'cuda' without importing torch for explicit CPU."""
    choice = (requested or "auto").strip().lower()
    if choice not in {"auto", "cpu", "cuda"}:
        raise ValueError(f"Unsupported device {requested!r}; expected 'auto', 'cpu', or 'cuda'.")
    if choice == "cpu":
        return "cpu"
    try:
        import torch  # type: ignore[import-not-found]
    except ImportError as exc:
        if choice == "cuda":
            raise IndicF5LoadError("PyTorch is not installed; cannot use --device cuda.") from exc
        return "cpu"
    has_cuda = bool(torch.cuda.is_available())
    if choice == "cuda" and not has_cuda:
        raise IndicF5LoadError("CUDA is not available; pass --device cpu or --device auto.")
    return "cuda" if has_cuda else "cpu"


def resolve_reference_transcript(
    explicit_text: str | None,
    ref_audio_path: Path | None,
) -> str:
    """Return explicit reference text or load the matching `.txt` sidecar if present."""
    if explicit_text and explicit_text.strip():
        return explicit_text.strip()
    if ref_audio_path is not None:
        sidecar = Path(ref_audio_path).with_suffix(".txt")
        if sidecar.is_file():
            return sidecar.read_text(encoding="utf-8-sig").strip()
    return ""


def array_to_pcm16_wav_bytes(audio_raw: Any, sample_rate: int = DEFAULT_SAMPLE_RATE) -> bytes | None:
    """Convert a 1D waveform (int16 or float array/list) to 16-bit mono PCM WAV bytes.

    Returns None when the output is empty, non-finite, or effectively silent.
    """
    import numpy as np  # type: ignore[import-not-found]

    arr = np.asarray(audio_raw)
    if arr.size == 0:
        return None
    if arr.dtype == np.int16:
        arr = arr.astype(np.float32) / 32768.0
    else:
        arr = arr.astype(np.float32)
    arr = np.squeeze(arr)
    if arr.ndim > 1:
        # Collapse multi-channel output to mono by averaging channels on the smaller axis.
        channel_axis = 0 if arr.shape[0] <= arr.shape[-1] else -1
        arr = arr.mean(axis=channel_axis)
    arr = np.atleast_1d(arr)
    if arr.size == 0 or not np.isfinite(arr).all():
        return None
    if float(np.abs(arr).max()) <= 0.001:
        return None

    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype("<i2").tobytes()
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16)
    return buf.getvalue()


class IndicF5LocalEngine:
    """Lazy-loading IndicF5 synthesizer supporting both CPU and CUDA."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "auto",
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        attempts: int = DEFAULT_ATTEMPTS,
        hf_token: str | None = None,
    ) -> None:
        if attempts < 1:
            raise ValueError(f"attempts must be >= 1, got {attempts}")
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        self.model_id = model_id
        self.requested_device = device
        self.device = device if device in {"cpu", "cuda"} else "auto"
        self.sample_rate = int(sample_rate)
        self.attempts = int(attempts)
        self._hf_token = hf_token if hf_token is not None else os.environ.get("HF_TOKEN")
        self._model: Any = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    def load(self) -> None:
        with self._lock:
            if self._model is not None:
                return
            resolved_device = resolve_device(self.requested_device)
            try:
                from transformers import AutoModel  # type: ignore[import-not-found]
            except ImportError as exc:
                raise IndicF5LoadError(
                    "IndicF5 dependencies are not installed in this environment. "
                    "See tools/indicf5_local/README.md for isolated venv setup."
                ) from exc

            load_kwargs: dict[str, Any] = {"trust_remote_code": True}
            if self._hf_token and self._hf_token.strip():
                load_kwargs["token"] = self._hf_token.strip()
            try:
                model = AutoModel.from_pretrained(self.model_id, **load_kwargs)
                model = model.to(resolved_device)
                model.eval()
            except Exception as exc:
                raise IndicF5LoadError(
                    f"Failed to load {self.model_id!r} on device {resolved_device!r}: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc

            self.device = resolved_device
            self._model = model

    def synthesize(
        self,
        text: str,
        ref_wav_bytes: bytes,
        ref_text: str,
        *,
        language: str = "auto",
    ) -> bytes:
        del language  # IndicF5 infers prosody from the text script and reference clip.
        if not self.is_loaded:
            self.load()

        with self._lock:
            with tempfile.TemporaryDirectory(prefix="indicf5_local_") as tmp_dir:
                ref_path = Path(tmp_dir) / "ref.wav"
                ref_path.write_bytes(ref_wav_bytes)
                last_error: str | None = None
                for _ in range(self.attempts):
                    try:
                        raw_audio = self._model(
                            text,
                            ref_audio_path=str(ref_path),
                            ref_text=ref_text,
                        )
                    except Exception as exc:
                        last_error = f"{type(exc).__name__}: {exc}"
                        raise RuntimeError(f"IndicF5 inference failed: {last_error}") from exc

                    wav_bytes = array_to_pcm16_wav_bytes(raw_audio, sample_rate=self.sample_rate)
                    if wav_bytes is not None:
                        return wav_bytes

        raise IndicF5NoAudioError(
            f"IndicF5 produced empty or silent audio in {self.attempts} attempts."
        )


def create_app(
    engine: SynthesisEngine,
    *,
    default_ref_audio: Path | None = None,
    default_ref_text: str | None = None,
    max_upload_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> FastAPI:
    """Create the local FastAPI app matching `ColabHTTPTTSBackend`."""
    resolved_default_ref = Path(default_ref_audio) if default_ref_audio is not None else None
    app = FastAPI(title="Mother AI Local IndicF5 TTS Server")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "backend": "indicf5_local",
            "model_name": engine.model_id,
            "device": engine.device,
            "loaded": bool(engine.is_loaded),
            "sample_rate": int(engine.sample_rate),
            "default_reference_configured": bool(
                resolved_default_ref is not None and resolved_default_ref.is_file()
            ),
            "candidates": ["indicf5"],
            "excluded": list(EXCLUDED_MODELS),
        }

    @app.post("/synthesize")
    async def synthesize_endpoint(
        text: str = Form(...),
        language: str = Form("auto"),
        model: str = Form("indicf5"),
        reference_text: str = Form(""),
        reference_audio: UploadFile | None = File(None),
    ) -> Response:
        cleaned_text = (text or "").strip()
        if not cleaned_text:
            return Response(content="text must not be empty.", status_code=400)

        selected_model = (model or "indicf5").strip().lower()
        if selected_model not in ALLOWED_MODELS:
            return Response(
                content=f"Unknown model {selected_model!r}. Excluded: {list(EXCLUDED_MODELS)}",
                status_code=400,
            )

        ref_wav: bytes | None = None
        sidecar_path: Path | None = None
        if reference_audio is not None:
            ref_wav = await reference_audio.read()
            if not ref_wav:
                return Response(content="Uploaded reference_audio is empty.", status_code=400)
            if len(ref_wav) > max_upload_bytes:
                return Response(
                    content=f"reference_audio exceeds maximum allowed size of {max_upload_bytes} bytes.",
                    status_code=413,
                )
        elif resolved_default_ref is not None:
            if not resolved_default_ref.is_file():
                return Response(
                    content=f"Default reference audio not found: {resolved_default_ref}",
                    status_code=400,
                )
            ref_size = resolved_default_ref.stat().st_size
            if ref_size <= 0:
                return Response(content="Default reference audio is empty.", status_code=400)
            if ref_size > max_upload_bytes:
                return Response(
                    content=f"Default reference audio exceeds {max_upload_bytes} bytes.",
                    status_code=413,
                )
            ref_wav = resolved_default_ref.read_bytes()
            sidecar_path = resolved_default_ref
        else:
            return Response(
                content="reference_audio is required (or pass --default-ref-audio on startup).",
                status_code=400,
            )

        explicit_ref_text = reference_text if (reference_text and reference_text.strip()) else None
        if explicit_ref_text is None and sidecar_path is None:
            return Response(
                content="reference_text is required: the exact words spoken in the reference clip.",
                status_code=400,
            )
        final_ref_text = resolve_reference_transcript(
            explicit_ref_text or default_ref_text,
            sidecar_path,
        )
        if not final_ref_text:
            return Response(
                content="reference_text is required: provide form field or same-named .txt sidecar.",
                status_code=400,
            )

        try:
            wav_bytes = engine.synthesize(
                cleaned_text,
                ref_wav,
                final_ref_text,
                language=language,
            )
        except IndicF5LoadError as exc:
            return Response(content=str(exc), status_code=503)
        except IndicF5NoAudioError as exc:
            return Response(content=str(exc), status_code=502)
        except ValueError as exc:
            return Response(content=str(exc), status_code=400)
        except RuntimeError as exc:
            return Response(content=str(exc), status_code=500)

        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "X-Mother-AI-Generated": "true",
                "X-Mother-AI-Label": "AI-generated",
                "X-Mother-AI-Memory-Type": "generated",
                "X-Mother-AI-Device": engine.device,
            },
        )

    return app


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run AI4Bharat IndicF5 locally (CPU or CUDA) behind a 127.0.0.1 HTTP server."
    )
    parser.add_argument("--host", default=DEFAULT_HOST, help="Loopback bind host (default: 127.0.0.1).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="Bind port (default: 8020).")
    parser.add_argument(
        "--device",
        default="auto",
        choices=["auto", "cpu", "cuda"],
        help="Inference device (default: auto; uses cuda if available, else cpu).",
    )
    parser.add_argument(
        "--model-id",
        default=DEFAULT_MODEL_ID,
        help="Hugging Face repo ID or local model directory (default: ai4bharat/IndicF5).",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=DEFAULT_SAMPLE_RATE,
        help="Output WAV sample rate in Hz (default: 24000).",
    )
    parser.add_argument(
        "--attempts",
        type=int,
        default=DEFAULT_ATTEMPTS,
        help="Max retries when IndicF5 emits silent/empty audio (default: 3).",
    )
    parser.add_argument(
        "--default-ref-audio",
        type=Path,
        default=None,
        help="Optional fallback reference WAV path if a client omits reference_audio.",
    )
    parser.add_argument(
        "--default-ref-text",
        type=str,
        default=None,
        help="Optional transcript for --default-ref-audio (otherwise reads same-named .txt).",
    )
    parser.add_argument(
        "--max-upload-bytes",
        type=int,
        default=DEFAULT_MAX_UPLOAD_BYTES,
        help="Maximum reference audio upload size in bytes (default: 25 MB).",
    )
    parser.add_argument(
        "--preload",
        action="store_true",
        help="Load IndicF5 weights at startup instead of on the first /synthesize request.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    import uvicorn

    parser = build_arg_parser()
    args = parser.parse_args(argv)
    host = validate_loopback_host(args.host)

    engine = IndicF5LocalEngine(
        model_id=args.model_id,
        device=args.device,
        sample_rate=args.sample_rate,
        attempts=args.attempts,
    )
    if args.preload:
        engine.load()

    app = create_app(
        engine,
        default_ref_audio=args.default_ref_audio,
        default_ref_text=args.default_ref_text,
        max_upload_bytes=args.max_upload_bytes,
    )
    uvicorn.run(app, host=host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
