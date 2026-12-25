"""Multilingual (Tamil, English, mixed) voice dataset measurement & TTS benchmark evaluator."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

from tqdm import tqdm

from app.core.config import Settings, get_settings
from app.schemas.voice import BenchmarkSentence, VoiceEvaluationRubricScores
from app.voice.audio_utils import (
    AudioFormatError,
    AudioValidationError,
    UploadTooLargeError,
    VoiceBackendUnavailableError,
    assert_safe_output_path,
    inspect_wav_bytes,
    synthesize_local_speech_wav,
)
from app.voice.tts import BaseTTSBackend, create_tts_backend, save_synthesized_audio

EVALUATION_DIMENSIONS: tuple[str, ...] = (
    "pronunciation_accuracy",
    "voice_similarity",
    "naturalness",
    "rhythm",
    "code_switching",
    "audio_artifacts",
)

BENCHMARK_SENTENCES: tuple[BenchmarkSentence, ...] = (
    # --- Tamil (12: 4 everyday, 4 question, 4 long) ---
    BenchmarkSentence(
        sentence_id="ta_01",
        language="ta",
        category="everyday",
        text="காலை வணக்கம், நல்லா தூங்கினீங்களா?",
        notes="Warm morning greeting",
    ),
    BenchmarkSentence(
        sentence_id="ta_02",
        language="ta",
        category="everyday",
        text="நேரத்துக்கு சாப்பிட்டு தண்ணி குடிங்க.",
        notes="Everyday care reminder",
    ),
    BenchmarkSentence(
        sentence_id="ta_03",
        language="ta",
        category="everyday",
        text="வெளியே மழை பெய்யுது, கவனமா போயிட்டு வாங்க.",
        notes="Weather and safety advice",
    ),
    BenchmarkSentence(
        sentence_id="ta_04",
        language="ta",
        category="everyday",
        text="சாயங்காலம் கோயிலுக்குப் போயிட்டு வந்தேன்.",
        notes="Simple past-tense daily update",
    ),
    BenchmarkSentence(
        sentence_id="ta_05",
        language="ta",
        category="question",
        text="இன்னைக்கு மத்தியானம் என்ன சமையல் பண்ணலாம்?",
        notes="Everyday question",
    ),
    BenchmarkSentence(
        sentence_id="ta_06",
        language="ta",
        category="question",
        text="உடம்பு இப்போ எப்படி இருக்கு, காய்ச்சல் குறைஞ்சுதா?",
        notes="Health check question",
    ),
    BenchmarkSentence(
        sentence_id="ta_07",
        language="ta",
        category="question",
        text="நாளைக்கு எத்தனை மணிக்கு வீட்டுக்கு வருவே?",
        notes="Schedule question",
    ),
    BenchmarkSentence(
        sentence_id="ta_08",
        language="ta",
        category="question",
        text="நான் சொன்ன மருந்து மாத்திரை எல்லாம் வாங்கிட்டியா?",
        notes="Reminder verification question",
    ),
    BenchmarkSentence(
        sentence_id="ta_09",
        language="ta",
        category="long",
        text="எந்த வேலை செஞ்சாலும் அவசரப்படாம நிதானமா யோசிச்சு செஞ்சா எல்லாம் நல்லபடியா நடக்கும்.",
        notes="Long advice sentence",
    ),
    BenchmarkSentence(
        sentence_id="ta_10",
        language="ta",
        category="long",
        text="வார இறுதி நாள்ல எல்லாரும் ஒண்ணா உட்கார்ந்து பேசினா மனசுக்கு ரொம்ப நிம்மதியா இருக்கும்.",
        notes="Long family reflection",
    ),
    BenchmarkSentence(
        sentence_id="ta_11",
        language="ta",
        category="long",
        text="தூரப் பயணம் போகும்போது பையும் முக்கியமான ஆவணங்களும் சரியா இருக்கான்னு ஒரு தடவை பார்த்துக்கோங்க.",
        notes="Long travel checklist",
    ),
    BenchmarkSentence(
        sentence_id="ta_12",
        language="ta",
        category="long",
        text="நேரம் கிடைக்கும்போது கொஞ்சம் ஓய்வு எடுத்துக்கிட்டு நல்ல பாட்டு கேட்டுக்கிட்டு சந்தோஷமா இருங்க.",
        notes="Long caring message",
    ),
    # --- English (12: 4 everyday, 4 question, 4 long) ---
    BenchmarkSentence(
        sentence_id="en_01",
        language="en",
        category="everyday",
        text="Good morning, please have your breakfast before leaving.",
        notes="Morning routine reminder",
    ),
    BenchmarkSentence(
        sentence_id="en_02",
        language="en",
        category="everyday",
        text="Call me once you reach the station safely.",
        notes="Everyday safety check-in",
    ),
    BenchmarkSentence(
        sentence_id="en_03",
        language="en",
        category="everyday",
        text="I kept warm coffee ready in the kitchen for you.",
        notes="Warm domestic remark",
    ),
    BenchmarkSentence(
        sentence_id="en_04",
        language="en",
        category="everyday",
        text="Do not skip your evening walk even if it is cloudy.",
        notes="Daily health habit",
    ),
    BenchmarkSentence(
        sentence_id="en_05",
        language="en",
        category="question",
        text="Did you sleep well last night or wake up early?",
        notes="Sleep inquiry",
    ),
    BenchmarkSentence(
        sentence_id="en_06",
        language="en",
        category="question",
        text="What time does your meeting finish this afternoon?",
        notes="Schedule question",
    ),
    BenchmarkSentence(
        sentence_id="en_07",
        language="en",
        category="question",
        text="Have you packed your umbrella and water bottle?",
        notes="Checklist question",
    ),
    BenchmarkSentence(
        sentence_id="en_08",
        language="en",
        category="question",
        text="Would you like rice or chapati for dinner tonight?",
        notes="Meal preference question",
    ),
    BenchmarkSentence(
        sentence_id="en_09",
        language="en",
        category="long",
        text="Take a deep breath whenever work feels overwhelming, because steady patience always helps you solve tough problems.",
        notes="Long encouraging advice",
    ),
    BenchmarkSentence(
        sentence_id="en_10",
        language="en",
        category="long",
        text="Remember to drink enough water throughout the day and step away from the computer screen every hour.",
        notes="Long wellness guidance",
    ),
    BenchmarkSentence(
        sentence_id="en_11",
        language="en",
        category="long",
        text="Even when our schedules get very busy during the week, sharing a quiet conversation in the evening matters most.",
        notes="Long conversational reflection",
    ),
    BenchmarkSentence(
        sentence_id="en_12",
        language="en",
        category="long",
        text="Double-check your travel tickets and charger before locking the front door tomorrow morning.",
        notes="Long travel reminder",
    ),
    # --- Tamil-English mixed / code-switched (12: 4 everyday, 4 question, 4 long) ---
    BenchmarkSentence(
        sentence_id="ta_en_01",
        language="ta-en",
        category="everyday",
        text="இன்னைக்கு office-ல ரொம்ப work இருக்கா?",
        notes="Mixed everyday check-in",
    ),
    BenchmarkSentence(
        sentence_id="ta_en_02",
        language="ta-en",
        category="everyday",
        text="Breakfast சாப்பிட்டுட்டு அப்புறமா phone பண்ணு.",
        notes="Mixed morning reminder",
    ),
    BenchmarkSentence(
        sentence_id="ta_en_03",
        language="ta-en",
        category="everyday",
        text="Evening traffic அதிகமா இருக்கும், metro-ல போ.",
        notes="Mixed commute advice",
    ),
    BenchmarkSentence(
        sentence_id="ta_en_04",
        language="ta-en",
        category="everyday",
        text="Doctor appointment நாளைக்கு morning ten o'clock இருக்கு.",
        notes="Mixed schedule statement",
    ),
    BenchmarkSentence(
        sentence_id="ta_en_05",
        language="ta-en",
        category="question",
        text="Weekend-ல வீட்டுக்கு வர plan இருக்கா?",
        notes="Mixed weekend question",
    ),
    BenchmarkSentence(
        sentence_id="ta_en_06",
        language="ta-en",
        category="question",
        text="Project review-ல எல்லாம் smooth-ஆ போச்சா?",
        notes="Mixed work question",
    ),
    BenchmarkSentence(
        sentence_id="ta_en_07",
        language="ta-en",
        category="question",
        text="Grocery list WhatsApp-ல அனுப்பிட்டியா?",
        notes="Mixed household question",
    ),
    BenchmarkSentence(
        sentence_id="ta_en_08",
        language="ta-en",
        category="question",
        text="Train ticket confirm ஆயிடுச்சா இல்ல waiting list-ஆ?",
        notes="Mixed travel question",
    ),
    BenchmarkSentence(
        sentence_id="ta_en_09",
        language="ta-en",
        category="long",
        text="Interview-க்கு முன்னாடி tension ஆகாம calm-ஆ இரு, உன்னோட preparation கண்டிப்பா help பண்ணும்.",
        notes="Long code-switched encouragement",
    ),
    BenchmarkSentence(
        sentence_id="ta_en_10",
        language="ta-en",
        category="long",
        text="Night late வரைக்கும் laptop பார்க்காம time-க்கு dinner முடிச்சிட்டு நல்லா rest எடு.",
        notes="Long code-switched health advice",
    ),
    BenchmarkSentence(
        sentence_id="ta_en_11",
        language="ta-en",
        category="long",
        text="Weather forecast-ல heavy rain சொல்லி இருக்காங்க, அதனால umbrella எடுத்துட்டு safe-ஆ போயிட்டு வா.",
        notes="Long code-switched weather caution",
    ),
    BenchmarkSentence(
        sentence_id="ta_en_12",
        language="ta-en",
        category="long",
        text="Family function-க்கு எல்லா relatives-உம் வராங்க, அதனால morning-ஏ ready ஆயிடு.",
        notes="Long code-switched family plan",
    ),
)


def _extract_segment_duration(row: Mapping[str, Any]) -> float:
    for key in ("duration_sec", "duration"):
        val = row.get(key)
        if isinstance(val, (int, float)) and val >= 0:
            return float(val)
    start = row.get("start")
    end = row.get("end")
    if isinstance(start, (int, float)) and isinstance(end, (int, float)) and end > start:
        return float(end - start)
    return 0.0


def measure_mother_voice_dataset(
    jsonl_path: Path | None = None,
    rows: Sequence[Mapping[str, Any]] | None = None,
    *,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Measure clean, verified, non-overlapping mother-only audio duration from dataset records."""
    if rows is not None:
        records = list(rows)
    elif jsonl_path is not None:
        dataset_path = Path(jsonl_path)
        if not dataset_path.exists() or not dataset_path.is_file():
            raise AudioValidationError(f"Voice dataset JSONL does not exist: {dataset_path}")
        records = []
        with dataset_path.open("r", encoding="utf-8") as fh:
            lines = fh.readlines()
        for line_num, raw_line in tqdm(
            enumerate(lines, start=1),
            total=len(lines),
            desc=f"Reading {dataset_path.name}",
            unit="line",
            leave=False,
            dynamic_ncols=True,
            mininterval=0.2,
            disable=not show_progress,
        ):
            line = raw_line.strip()
            if not line:
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise AudioValidationError(
                    f"Invalid JSON on line {line_num} of {dataset_path}: {exc}"
                ) from exc
            if isinstance(item, Mapping):
                records.append(item)
    else:
        records = []

    total_segments = len(records)
    clean_segments = 0
    clean_seconds = 0.0
    languages: dict[str, int] = {}

    for row in tqdm(
        records,
        desc="Measuring voice dataset",
        unit="seg",
        leave=False,
        dynamic_ncols=True,
        mininterval=0.2,
        disable=not show_progress,
    ):
        if row.get("speaker") != "mother":
            continue
        if row.get("verified") is False:
            continue
        if bool(row.get("overlapping", False)):
            continue
        if bool(row.get("noisy", False)):
            continue
        if bool(row.get("clipped", False)):
            continue
        if row.get("usable", True) is False:
            continue

        dur = _extract_segment_duration(row)
        clean_segments += 1
        clean_seconds += dur
        lang = str(row.get("language") or "unknown")
        languages[lang] = languages.get(lang, 0) + 1

    clean_seconds_rounded = round(clean_seconds, 3)
    clean_minutes = round(clean_seconds / 60.0, 4)
    usable_ratio = round(clean_segments / total_segments, 4) if total_segments > 0 else 0.0

    return {
        "total_segments": total_segments,
        "mother_clean_segments": clean_segments,
        "mother_clean_seconds": clean_seconds_rounded,
        "mother_clean_minutes": clean_minutes,
        "usable_ratio": usable_ratio,
        "languages": languages,
    }


def _aggregate_rubric(
    items: Sequence[dict[str, Any]],
    ratings: Mapping[str, Mapping[str, float]] | None,
) -> dict[str, Any]:
    if not ratings:
        return {
            "status": "pending_human_or_colab_review",
            "dimensions": {dim: None for dim in EVALUATION_DIMENSIONS},
            "rated_sentences": 0,
        }

    sums: dict[str, float] = {dim: 0.0 for dim in EVALUATION_DIMENSIONS}
    counts: dict[str, int] = {dim: 0 for dim in EVALUATION_DIMENSIONS}
    rated_sentences = 0

    for item in items:
        rubric = item.get("rubric_scores")
        if not isinstance(rubric, dict):
            continue
        any_scored = False
        for dim in EVALUATION_DIMENSIONS:
            val = rubric.get(dim)
            if isinstance(val, (int, float)):
                sums[dim] += float(val)
                counts[dim] += 1
                any_scored = True
        if any_scored:
            rated_sentences += 1

    if rated_sentences == 0:
        return {
            "status": "pending_human_or_colab_review",
            "dimensions": {dim: None for dim in EVALUATION_DIMENSIONS},
            "rated_sentences": 0,
        }

    return {
        "status": "scored",
        "dimensions": {
            dim: (round(sums[dim] / counts[dim], 3) if counts[dim] > 0 else None)
            for dim in EVALUATION_DIMENSIONS
        },
        "rated_sentences": rated_sentences,
    }


def evaluate_tts_benchmark(
    tts_backend: BaseTTSBackend,
    *,
    sentences: Sequence[BenchmarkSentence] = BENCHMARK_SENTENCES,
    reference_audio_path: Path | None = None,
    reference_audio_bytes: bytes | None = None,
    ratings: Mapping[str, Mapping[str, float]] | None = None,
    output_audio_dir: Path | None = None,
    settings: Settings | None = None,
    show_progress: bool = True,
) -> dict[str, Any]:
    """Synthesize benchmark sentences, verify acoustic integrity, and summarize per-language metrics."""
    if output_audio_dir is not None:
        raw_dirs = (
            (settings.raw_audio_dir, settings.raw_text_dir, Path("./data/raw"))
            if settings is not None
            else (Path("./data/raw"),)
        )
        assert_safe_output_path(output_audio_dir, raw_dirs=raw_dirs)

    items: list[dict[str, Any]] = []
    by_lang_accum: dict[str, list[dict[str, Any]]] = {"ta": [], "en": [], "ta-en": []}

    with tqdm(
        sentences,
        desc="TTS benchmark",
        unit="sent",
        dynamic_ncols=True,
        disable=not show_progress,
    ) as pbar:
        for sentence in pbar:
            pbar.set_postfix(
                lang=sentence.language,
                id=sentence.sentence_id,
                refresh=False,
            )
            t0 = time.perf_counter()
            result = tts_backend.synthesize(
                sentence.text,
                language=sentence.language,
                reference_audio_bytes=reference_audio_bytes,
                reference_audio_path=reference_audio_path,
            )
            latency_sec = round(time.perf_counter() - t0, 4)

            metrics = inspect_wav_bytes(result.audio_bytes)
            duration_sec = float(metrics["duration_sec"])
            rms_dbfs = float(metrics["rms_dbfs"])
            clipping_ratio = float(metrics["clipping_ratio"])
            rtf = round(latency_sec / duration_sec, 4) if duration_sec > 0 else 0.0

            passed = (
                duration_sec > 0.0
                and rms_dbfs > -60.0
                and clipping_ratio < 0.05
                and result.ai_generated is True
            )

            saved_wav: str | None = None
            if output_audio_dir is not None:
                _, wav_path, _ = save_synthesized_audio(
                    result,
                    output_audio_dir,
                    source_text=sentence.text,
                    settings=settings,
                    audio_id=sentence.sentence_id,
                )
                saved_wav = str(wav_path.as_posix())

            rubric_dict: dict[str, float | None] | None = None
            if ratings and sentence.sentence_id in ratings:
                validated_rubric = VoiceEvaluationRubricScores(**ratings[sentence.sentence_id])
                rubric_dict = validated_rubric.model_dump()

            item_record: dict[str, Any] = {
                "sentence_id": sentence.sentence_id,
                "language": sentence.language,
                "category": sentence.category,
                "passed": passed,
                "duration_sec": duration_sec,
                "latency_sec": latency_sec,
                "rtf": rtf,
                "rms_dbfs": rms_dbfs,
                "clipping_ratio": clipping_ratio,
                "backend": result.backend,
                "model_name": result.model_name,
                "reference_used": result.reference_used,
                "ai_generated": result.ai_generated,
                "ai_generated_label": result.ai_generated_label,
                "memory_type": result.memory_type,
            }
            if saved_wav is not None:
                item_record["output_wav"] = saved_wav
            if rubric_dict is not None:
                item_record["rubric_scores"] = rubric_dict

            items.append(item_record)
            by_lang_accum.setdefault(sentence.language, []).append(item_record)

    total_sentences = len(items)
    passed_sentences = sum(1 for item in items if item["passed"])

    def _summarize(group: Sequence[dict[str, Any]]) -> dict[str, Any]:
        count = len(group)
        if count == 0:
            return {
                "total": 0,
                "passed": 0,
                "avg_duration_sec": 0.0,
                "avg_latency_sec": 0.0,
                "avg_rtf": 0.0,
                "avg_rms_dbfs": -96.0,
                "max_clipping_ratio": 0.0,
            }
        return {
            "total": count,
            "passed": sum(1 for g in group if g["passed"]),
            "avg_duration_sec": round(sum(g["duration_sec"] for g in group) / count, 4),
            "avg_latency_sec": round(sum(g["latency_sec"] for g in group) / count, 4),
            "avg_rtf": round(sum(g["rtf"] for g in group) / count, 4),
            "avg_rms_dbfs": round(sum(g["rms_dbfs"] for g in group) / count, 2),
            "max_clipping_ratio": round(max(g["clipping_ratio"] for g in group), 6),
        }

    return {
        "ai_generated": True,
        "ai_generated_label": "AI-generated",
        "memory_type": "generated",
        "excluded_models": ["XTTS-v2 (no Tamil support)"],
        "total_sentences": total_sentences,
        "passed_sentences": passed_sentences,
        "pass_rate": round(passed_sentences / total_sentences, 4) if total_sentences else 0.0,
        "overall": _summarize(items),
        "by_language": {
            lang: _summarize(group) for lang, group in by_lang_accum.items()
        },
        "rubric_dimensions": list(EVALUATION_DIMENSIONS),
        "rubric_summary": _aggregate_rubric(items, ratings),
        "items": items,
    }


def _synthetic_dataset_rows() -> list[dict[str, Any]]:
    return [
        {"segment_id": "syn_01", "speaker": "mother", "verified": True, "overlapping": False, "duration_sec": 4.2, "language": "ta"},
        {"segment_id": "syn_02", "speaker": "mother", "verified": True, "overlapping": False, "duration_sec": 3.8, "language": "ta-en"},
        {"segment_id": "syn_03", "speaker": "mother", "verified": True, "overlapping": False, "duration_sec": 5.0, "language": "en"},
        {"segment_id": "syn_04", "speaker": "son", "verified": True, "overlapping": False, "duration_sec": 3.5, "language": "ta"},
        {"segment_id": "syn_05", "speaker": "mother", "verified": True, "overlapping": True, "duration_sec": 2.5, "language": "ta"},
        {"segment_id": "syn_06", "speaker": "mother", "verified": False, "overlapping": False, "duration_sec": 4.0, "language": "ta"},
    ]


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Measure mother-only voice dataset usability and run 36-sentence TTS benchmark."
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="Run with in-memory synthetic reference WAV and synthetic voice dataset rows.",
    )
    parser.add_argument("--voice-dataset", type=Path, default=None, help="Path to voice_dataset.jsonl.")
    parser.add_argument("--reference-audio", type=Path, default=None, help="Read-only reference clip path.")
    parser.add_argument(
        "--backend",
        type=str,
        default=None,
        choices=["auto", "local_fallback", "colab_http", "indicf5", "indic_speak"],
        help="TTS backend override.",
    )
    parser.add_argument("--colab-url", type=str, default=None, help="Optional remote Colab/Kaggle TTS URL.")
    parser.add_argument(
        "--export-benchmark",
        type=Path,
        default=None,
        help="Optional JSON path to export the 36 benchmark sentences.",
    )
    parser.add_argument("--ratings", type=Path, default=None, help="Optional rubric ratings JSON path.")
    parser.add_argument("--report-out", type=Path, default=None, help="Optional evaluation report JSON path.")
    parser.add_argument(
        "--output-audio-dir",
        type=Path,
        default=None,
        help="Optional directory to save synthesized benchmark WAVs.",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    if args.colab_url:
        settings = settings.model_copy(update={"voice_tts_colab_url": args.colab_url})

    raw_dirs = (settings.raw_audio_dir, settings.raw_text_dir, Path("./data/raw"))

    try:
        if args.export_benchmark is not None:
            safe_bench_path = assert_safe_output_path(args.export_benchmark, raw_dirs=raw_dirs)
            safe_bench_path.parent.mkdir(parents=True, exist_ok=True)
            safe_bench_path.write_text(
                json.dumps([s.model_dump() for s in BENCHMARK_SENTENCES], indent=2, ensure_ascii=False),
                encoding="utf-8",
            )

        ratings_data: dict[str, dict[str, float]] | None = None
        if args.ratings is not None:
            if not args.ratings.exists() or not args.ratings.is_file():
                raise AudioValidationError(f"Ratings JSON file does not exist: {args.ratings}")
            ratings_data = json.loads(args.ratings.read_text(encoding="utf-8"))

        if args.synthetic:
            dataset_metrics = measure_mother_voice_dataset(rows=_synthetic_dataset_rows())
            ref_bytes = synthesize_local_speech_wav(
                "அம்மா test reference voice sample",
                "ta-en",
                sample_rate=settings.voice_tts_default_sample_rate,
            )
            ref_path = None
        else:
            dataset_metrics = (
                measure_mother_voice_dataset(jsonl_path=args.voice_dataset)
                if args.voice_dataset is not None
                else measure_mother_voice_dataset(rows=[])
            )
            ref_bytes = None
            ref_path = args.reference_audio or settings.voice_default_reference_audio

        tts_backend = create_tts_backend(settings, override=args.backend)
        benchmark_report = evaluate_tts_benchmark(
            tts_backend,
            reference_audio_path=ref_path,
            reference_audio_bytes=ref_bytes,
            ratings=ratings_data,
            output_audio_dir=args.output_audio_dir,
            settings=settings,
        )
        full_report: dict[str, Any] = {
            "ai_generated": True,
            "ai_generated_label": "AI-generated",
            "memory_type": "generated",
            "synthetic_mode": bool(args.synthetic),
            "dataset_metrics": dataset_metrics,
            "benchmark": benchmark_report,
        }

        if args.report_out is not None:
            safe_report_path = assert_safe_output_path(args.report_out, raw_dirs=raw_dirs)
            safe_report_path.parent.mkdir(parents=True, exist_ok=True)
            safe_report_path.write_text(
                json.dumps(full_report, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
    except (
        AudioValidationError,
        AudioFormatError,
        UploadTooLargeError,
        VoiceBackendUnavailableError,
        json.JSONDecodeError,
    ) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        raise SystemExit(1) from exc

    print(json.dumps(full_report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
