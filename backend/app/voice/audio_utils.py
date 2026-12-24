"""Pure-stdlib audio validation, normalization, inspection, and CPU fallback synthesis."""

from __future__ import annotations

import io
import math
import struct
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any, Awaitable, Callable, Sequence

SUPPORTED_AUDIO_EXTENSIONS: frozenset[str] = frozenset(
    {".wav", ".mp3", ".m4a", ".ogg", ".opus", ".flac", ".webm"}
)
_DEFAULT_RAW_DIRS: tuple[Path, ...] = (Path("./data/raw"),)


class AudioValidationError(ValueError):
    """Raised on empty/missing audio, invalid paths, or unknown backend names (HTTP 400/422)."""


class AudioFormatError(ValueError):
    """Raised on unsupported or corrupt audio formats or missing FFmpeg fallback (HTTP 415)."""


class UploadTooLargeError(ValueError):
    """Raised when an upload or referenced local audio file exceeds max allowed bytes (HTTP 413)."""


class VoiceBackendUnavailableError(RuntimeError):
    """Raised when an explicitly requested remote or optional voice backend is unavailable (HTTP 503)."""


def _contains_data_raw_segments(path: Path) -> bool:
    parts = [part.lower() for part in path.parts]
    for idx in range(len(parts) - 1):
        if parts[idx] == "data" and parts[idx + 1] == "raw":
            return True
    return False


def _is_relative_to_ci(child: Path, parent: Path) -> bool:
    try:
        return child.is_relative_to(parent)
    except AttributeError:
        pass
    child_str = str(child).lower()
    parent_str = str(parent).lower().rstrip("\\/")
    return child_str == parent_str or child_str.startswith(parent_str + "\\") or child_str.startswith(parent_str + "/")


def assert_safe_output_path(
    path: Path,
    raw_dirs: Sequence[Path] | None = None,
) -> Path:
    """Resolve `path` and raise AudioValidationError if it targets read-only raw data."""
    candidate = Path(path)
    resolved = candidate.resolve()

    if _contains_data_raw_segments(candidate) or _contains_data_raw_segments(resolved):
        raise AudioValidationError(
            f"Refusing to write inside read-only data/raw directory: {candidate}"
        )

    effective_raw_dirs = tuple(raw_dirs) if raw_dirs is not None else _DEFAULT_RAW_DIRS
    for raw_dir in effective_raw_dirs:
        raw_resolved = Path(raw_dir).resolve()
        if resolved == raw_resolved or _is_relative_to_ci(resolved, raw_resolved):
            raise AudioValidationError(
                f"Refusing to write inside protected raw directory ({raw_dir}): {candidate}"
            )
        # Case-insensitive check for Windows paths resolved with different casing
        if str(resolved).lower() == str(raw_resolved).lower() or _is_relative_to_ci(
            Path(str(resolved).lower()), Path(str(raw_resolved).lower())
        ):
            raise AudioValidationError(
                f"Refusing to write inside protected raw directory ({raw_dir}): {candidate}"
            )

    return resolved


def read_bounded_bytes(read_fn: Callable[[int], bytes], max_bytes: int) -> bytes:
    """Read bytes from a synchronous chunk reader up to `max_bytes`, failing fast if exceeded."""
    if max_bytes <= 0:
        raise AudioValidationError(f"max_bytes must be positive, got {max_bytes}")

    chunk_size = min(65536, max_bytes + 1)
    buf = bytearray()
    while True:
        chunk = read_fn(chunk_size)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise UploadTooLargeError(
                f"Audio payload exceeds maximum allowed size of {max_bytes} bytes."
            )
    return bytes(buf)


async def read_upload_bounded(
    read_fn: Callable[[int], Awaitable[bytes]],
    max_bytes: int,
) -> bytes:
    """Read bytes from an async UploadFile reader up to `max_bytes`, failing fast if exceeded."""
    if max_bytes <= 0:
        raise AudioValidationError(f"max_bytes must be positive, got {max_bytes}")

    chunk_size = min(65536, max_bytes + 1)
    buf = bytearray()
    while True:
        chunk = await read_fn(chunk_size)
        if not chunk:
            break
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise UploadTooLargeError(
                f"Uploaded audio exceeds maximum allowed size of {max_bytes} bytes."
            )
    return bytes(buf)


def read_file_bounded(path: Path, max_bytes: int) -> bytes:
    """Safely open a local file strictly read-only, enforcing existence, file check, and size limit."""
    if max_bytes <= 0:
        raise AudioValidationError(f"max_bytes must be positive, got {max_bytes}")

    candidate = Path(path)
    try:
        if not candidate.exists() or not candidate.is_file():
            raise AudioValidationError(
                f"Audio file does not exist or is not a regular file: {candidate}"
            )
        file_size = candidate.stat().st_size
    except OSError as exc:
        raise AudioValidationError(f"Unable to access audio file {candidate}: {exc}") from exc

    if file_size > max_bytes:
        raise UploadTooLargeError(
            f"Audio file {candidate} ({file_size} bytes) exceeds limit of {max_bytes} bytes."
        )

    try:
        with candidate.open("rb") as fh:
            return read_bounded_bytes(fh.read, max_bytes)
    except OSError as exc:
        raise AudioValidationError(f"Unable to read audio file {candidate}: {exc}") from exc


def _estimate_pitch_hz(mono_samples: list[int], sample_rate: int) -> float:
    """Estimate fundamental pitch (Hz) via zero-crossing rate over active frames, clamped to [85, 320]."""
    if not mono_samples or sample_rate <= 0:
        return 195.0

    peak = max(abs(s) for s in mono_samples)
    if peak == 0:
        return 195.0

    frame_len = max(1, int(sample_rate * 0.02))
    threshold = max(150.0, peak * 0.15)
    active_samples = 0
    pos_crossings = 0

    for start in range(0, len(mono_samples), frame_len):
        frame = mono_samples[start : start + frame_len]
        if len(frame) < 4:
            continue
        frame_peak = max(abs(s) for s in frame)
        if frame_peak < threshold:
            continue
        active_samples += len(frame) - 1
        for i in range(1, len(frame)):
            if frame[i - 1] <= 0 < frame[i]:
                pos_crossings += 1

    if active_samples <= 0 or pos_crossings <= 0:
        return 195.0

    estimated = (pos_crossings * sample_rate) / active_samples
    return round(max(85.0, min(320.0, estimated)), 2)


def inspect_wav_bytes(data: bytes, clip_threshold: int = 32760) -> dict[str, Any]:
    """Validate 16-bit PCM RIFF/WAVE bytes and compute acoustic quality metrics."""
    if not data:
        raise AudioFormatError("WAV audio data is empty.")

    try:
        with wave.open(io.BytesIO(data), "rb") as wf:
            sample_rate = wf.getframerate()
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            n_frames = wf.getnframes()

            if sample_width != 2:
                raise AudioFormatError(
                    f"Unsupported WAV sample width: {sample_width} bytes (expected 2 for 16-bit PCM)."
                )
            if channels <= 0 or sample_rate <= 0 or n_frames <= 0:
                raise AudioFormatError("WAV header contains invalid or empty stream parameters.")

            raw = wf.readframes(n_frames)
    except (wave.Error, EOFError, struct.error) as exc:
        raise AudioFormatError(f"Invalid or corrupt WAV audio: {exc}") from exc

    frame_bytes = channels * 2
    usable_len = len(raw) - (len(raw) % frame_bytes)
    if usable_len == 0:
        raise AudioFormatError("WAV audio contains no PCM frames.")

    total_samples = usable_len // 2
    samples = struct.unpack(f"<{total_samples}h", raw[:usable_len])

    sum_sq = 0.0
    peak = 0
    clipped = 0
    for s in samples:
        a = abs(s)
        if a > peak:
            peak = a
        if a >= clip_threshold:
            clipped += 1
        sum_sq += s * s

    rms = math.sqrt(sum_sq / total_samples) if total_samples else 0.0
    rms_dbfs = round(20.0 * math.log10(rms / 32768.0), 2) if rms > 0 else -96.0
    peak_dbfs = round(20.0 * math.log10(peak / 32768.0), 2) if peak > 0 else -96.0
    clipping_ratio = round(clipped / total_samples, 6) if total_samples else 0.0

    if channels == 1:
        mono = list(samples)
    else:
        mono = [
            int(sum(samples[i : i + channels]) / channels)
            for i in range(0, len(samples), channels)
        ]

    actual_frames = len(mono)
    duration_sec = round(actual_frames / sample_rate, 4)
    estimated_pitch_hz = _estimate_pitch_hz(mono, sample_rate)

    return {
        "sample_rate": sample_rate,
        "channels": channels,
        "sample_width": sample_width,
        "n_frames": actual_frames,
        "duration_sec": duration_sec,
        "rms_dbfs": rms_dbfs,
        "peak_dbfs": peak_dbfs,
        "clipping_ratio": clipping_ratio,
        "estimated_pitch_hz": estimated_pitch_hz,
    }


def _pack_pcm16_mono_wav(samples: Sequence[int], sample_rate: int) -> bytes:
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        clamped = [max(-32768, min(32767, int(s))) for s in samples]
        wf.writeframes(struct.pack(f"<{len(clamped)}h", *clamped))
    return out.getvalue()


def _downmix_and_resample_pcm16(
    samples: tuple[int, ...],
    channels: int,
    src_rate: int,
    dst_rate: int,
) -> list[int]:
    if channels == 1:
        mono: list[float] = [float(s) for s in samples]
    else:
        mono = [
            sum(samples[i : i + channels]) / channels
            for i in range(0, len(samples), channels)
        ]

    if not mono:
        return []
    if src_rate == dst_rate:
        return [int(round(x)) for x in mono]

    dst_count = max(1, int(round(len(mono) * dst_rate / src_rate)))
    if len(mono) == 1:
        return [int(round(mono[0]))] * dst_count

    ratio = (len(mono) - 1) / max(1, dst_count - 1) if dst_count > 1 else 0.0
    resampled: list[int] = []
    max_idx = len(mono) - 1
    for i in range(dst_count):
        pos = i * ratio
        left = int(pos)
        right = min(left + 1, max_idx)
        frac = pos - left
        val = mono[left] * (1.0 - frac) + mono[right] * frac
        resampled.append(int(round(val)))
    return resampled


def _convert_via_ffmpeg(audio_bytes: bytes, suffix: str, sample_rate: int) -> bytes:
    safe_suffix = suffix if suffix.startswith(".") and len(suffix) <= 10 else ".bin"
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_path = Path(tmp_dir)
        src_path = tmp_path / f"input{safe_suffix}"
        dst_path = tmp_path / "normalized.wav"
        src_path.write_bytes(audio_bytes)

        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            str(src_path),
            "-ac",
            "1",
            "-ar",
            str(sample_rate),
            "-c:a",
            "pcm_s16le",
            str(dst_path),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        except FileNotFoundError as exc:
            raise AudioFormatError(
                "FFmpeg is not installed on PATH; unable to decode non-16-bit or compressed audio."
            ) from exc
        except OSError as exc:
            raise AudioFormatError(f"Failed to invoke FFmpeg for audio conversion: {exc}") from exc

        if proc.returncode != 0 or not dst_path.exists():
            detail = (proc.stderr or "").strip()[-300:]
            raise AudioFormatError(f"FFmpeg audio conversion failed: {detail or 'unknown error'}")

        out_bytes = dst_path.read_bytes()

    inspect_wav_bytes(out_bytes)
    return out_bytes


def normalize_audio_to_wav_bytes(
    audio_bytes: bytes,
    filename: str | None = None,
    sample_rate: int = 16000,
) -> bytes:
    """Validate and normalize audio bytes into 16 kHz mono 16-bit PCM WAV bytes."""
    if not audio_bytes:
        raise AudioValidationError("Audio input is empty.")
    if sample_rate <= 0:
        raise AudioValidationError(f"sample_rate must be positive, got {sample_rate}")

    ext = Path(filename).suffix.lower() if filename else ""
    if ext and ext not in SUPPORTED_AUDIO_EXTENSIONS:
        raise AudioFormatError(
            f"Unsupported audio file extension {ext!r}. Supported: {sorted(SUPPORTED_AUDIO_EXTENSIONS)}"
        )

    is_riff_wav = len(audio_bytes) >= 12 and audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE"
    if is_riff_wav:
        try:
            with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
                nchannels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                framerate = wf.getframerate()
                nframes = wf.getnframes()

                if nchannels <= 0 or framerate <= 0 or nframes <= 0:
                    raise AudioFormatError("WAV audio has invalid or empty stream parameters.")

                if sampwidth != 2:
                    # Non-16-bit WAV (e.g., 24-bit/32-bit PCM) falls back to FFmpeg
                    pass
                else:
                    raw = wf.readframes(nframes)
                    frame_bytes = nchannels * 2
                    usable_len = len(raw) - (len(raw) % frame_bytes)
                    if usable_len == 0:
                        raise AudioFormatError("WAV audio contains no readable PCM frames.")
                    if nchannels == 1 and framerate == sample_rate:
                        return audio_bytes
                    total_samples = usable_len // 2
                    samples = struct.unpack(f"<{total_samples}h", raw[:usable_len])
                    mono_resampled = _downmix_and_resample_pcm16(
                        samples, nchannels, framerate, sample_rate
                    )
                    return _pack_pcm16_mono_wav(mono_resampled, sample_rate)
        except (wave.Error, EOFError, struct.error) as exc:
            raise AudioFormatError(f"Corrupt WAV audio: {exc}") from exc

        return _convert_via_ffmpeg(audio_bytes, suffix=".wav", sample_rate=sample_rate)

    if ext == ".wav":
        raise AudioFormatError("File has .wav extension but lacks a valid RIFF/WAVE header.")

    return _convert_via_ffmpeg(audio_bytes, suffix=ext or ".bin", sample_rate=sample_rate)


def synthesize_local_speech_wav(
    text: str,
    language: str,
    sample_rate: int = 16000,
    reference_profile: dict[str, Any] | None = None,
) -> bytes:
    """Synthesize pleasant, audible, non-clipped 16-bit mono PCM speech-like WAV audio."""
    cleaned = text.strip()
    if not cleaned:
        raise AudioValidationError("Cannot synthesize empty text.")
    if sample_rate <= 0:
        raise AudioValidationError(f"sample_rate must be positive, got {sample_rate}")

    base_pitch = 195.0
    target_amp = 13500.0
    if reference_profile:
        raw_pitch = reference_profile.get("estimated_pitch_hz")
        if isinstance(raw_pitch, (int, float)) and math.isfinite(raw_pitch):
            base_pitch = max(95.0, min(300.0, float(raw_pitch)))
        raw_rms = reference_profile.get("rms_dbfs")
        if isinstance(raw_rms, (int, float)) and math.isfinite(raw_rms):
            # Keep output comfortably audible and cleanly below clipping regardless of ref loudness
            scale = max(0.75, min(1.25, 1.0 + (float(raw_rms) + 18.0) * 0.015))
            target_amp = max(9500.0, min(17500.0, target_amp * scale))

    # Slight prosodic base shift for Tamil vs English vs code-switched cadence
    if language == "ta":
        base_pitch = max(95.0, min(300.0, base_pitch * 0.97))
    elif language == "ta-en":
        base_pitch = max(95.0, min(300.0, base_pitch * 1.01))

    duration_sec = max(0.6, min(15.0, 0.45 + 0.055 * len(cleaned)))
    n_samples = int(round(duration_sec * sample_rate))

    # Build deterministic syllable sequence from text characters
    tokens = [tok for tok in cleaned.split() if tok] or [cleaned]
    syllables: list[tuple[int, float, bool]] = []
    for word_idx, word in enumerate(tokens):
        # 1 to 3 syllables per word depending on length
        syl_count = max(1, min(4, (len(word) + 2) // 3))
        for s_idx in range(syl_count):
            seed_val = sum(ord(ch) for ch in word) + s_idx * 31 + word_idx * 17
            syllables.append((seed_val, 1.0, False))
        if word_idx < len(tokens) - 1:
            syllables.append((0, 0.25, True))  # brief inter-word pause

    total_weight = sum(item[1] for item in syllables) or 1.0
    samples: list[int] = [0] * n_samples

    fade_in_samples = min(n_samples // 4, int(0.025 * sample_rate))
    fade_out_samples = min(n_samples // 4, int(0.045 * sample_rate))

    phase = 0.0
    cursor = 0
    for idx, (seed_val, weight, is_pause) in enumerate(syllables):
        if idx == len(syllables) - 1:
            seg_len = n_samples - cursor
        else:
            seg_len = max(1, int(round(n_samples * (weight / total_weight))))
            seg_len = min(seg_len, n_samples - cursor)
        if seg_len <= 0:
            continue

        if is_pause:
            cursor += seg_len
            continue

        # Smooth vowel-like formant weights and gentle pitch contour per syllable
        pitch_mod = 1.0 + 0.07 * math.sin((seed_val % 13) * 0.5) - 0.04 * (cursor / max(1, n_samples))
        f0 = base_pitch * pitch_mod
        vowel_color = (seed_val % 5) / 5.0
        h2_w = 0.45 + 0.15 * vowel_color
        h3_w = 0.22 + 0.12 * (1.0 - vowel_color)
        h4_w = 0.10 + 0.06 * math.sin(seed_val)
        norm_factor = 1.0 / (1.0 + h2_w + h3_w + h4_w)

        for local_i in range(seg_len):
            global_i = cursor + local_i
            t = global_i / sample_rate
            u = local_i / max(1, seg_len - 1)
            # Raised-cosine syllable envelope with warm sustain
            syl_env = math.sin(math.pi * u) ** 0.7
            vibrato = 1.0 + 0.012 * math.sin(2.0 * math.pi * 5.2 * t)
            inst_f0 = f0 * vibrato
            phase += (2.0 * math.pi * inst_f0) / sample_rate

            wave_val = (
                math.sin(phase)
                + h2_w * math.sin(2.0 * phase + 0.2)
                + h3_w * math.sin(3.0 * phase + 0.4)
                + h4_w * math.sin(4.0 * phase)
            ) * norm_factor

            env = syl_env
            if global_i < fade_in_samples and fade_in_samples > 0:
                env *= global_i / fade_in_samples
            if global_i >= n_samples - fade_out_samples and fade_out_samples > 0:
                env *= (n_samples - 1 - global_i) / fade_out_samples

            sample_val = int(round(target_amp * env * wave_val))
            samples[global_i] = max(-28000, min(28000, sample_val))

        cursor += seg_len

    return _pack_pcm16_mono_wav(samples, sample_rate)
