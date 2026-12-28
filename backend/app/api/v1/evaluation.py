"""Read-only access to the score reports saved by the evaluation commands."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends

from app.api.deps import get_chat_settings
from app.core.config import Settings
from app.core.personas import get_persona_registry
from app.schemas.evaluation import (
    ChatExperimentScores,
    ChatReport,
    EvaluationResults,
    RetrievalModeScores,
    RetrievalReport,
    VoiceLanguageScores,
    VoiceReport,
)

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


def _retrieval_report(base: dict[str, Any], data: dict[str, Any]) -> RetrievalReport:
    modes = data["modes"]
    # Every mode answers the same questions.
    first = next(iter(modes.values()))
    answerable, unanswerable = first["answerable_count"], first["unanswerable_count"]
    return RetrievalReport(
        **base,
        total_questions=data["total_questions"],
        answerable_questions=answerable,
        unanswerable_questions=unanswerable,
        indexed_points=data.get("indexed_points"),
        modes=[
            RetrievalModeScores(
                mode=mode,
                recall_at_5=scores["recall_at_5"] if answerable else None,
                mrr=scores["mrr"] if answerable else None,
                abstention_rate=scores["unanswerable_abstention_rate"] if unanswerable else None,
            )
            for mode, scores in modes.items()
        ],
    )


def _chat_report(base: dict[str, Any], data: dict[str, Any]) -> ChatReport:
    experiments = data["experiments"]
    first = next(iter(experiments.values()))
    answerable = first["answerable_cases"]
    unanswerable = first["unanswerable_cases"]
    identity = first["identity_cases"]
    total = data["total_cases"]
    return ChatReport(
        **base,
        provider=data.get("provider"),
        model=data.get("model"),
        total_questions=total,
        answerable_questions=answerable,
        unanswerable_questions=unanswerable,
        identity_questions=identity,
        experiments=[
            ChatExperimentScores(
                experiment=name,
                grounded_rate=scores["grounded_rate"] if answerable else None,
                expected_source_hit_rate=scores["expected_source_hit_rate"] if answerable else None,
                abstention_accuracy=scores["abstention_accuracy"] if unanswerable else None,
                identity_disclosure_rate=scores["identity_disclosure_rate"] if identity else None,
                ungrounded_claim_rate=scores["ungrounded_claim_rate"] if total else None,
                avg_latency_ms=scores["avg_latency_ms"] if total else None,
            )
            for name, scores in experiments.items()
        ],
    )


def _voice_report(base: dict[str, Any], data: dict[str, Any]) -> VoiceReport:
    benchmark = data["benchmark"]
    rubric = benchmark.get("rubric_summary", {})
    return VoiceReport(
        **base,
        synthetic=bool(data.get("synthetic_mode")),
        backends=sorted({i["backend"] for i in benchmark.get("items", []) if i.get("backend")}),
        total_sentences=benchmark["total_sentences"],
        passed_sentences=benchmark["passed_sentences"],
        languages=[
            VoiceLanguageScores(
                language=language,
                total=scores["total"],
                passed=scores["passed"],
                avg_latency_sec=scores.get("avg_latency_sec"),
            )
            for language, scores in benchmark["by_language"].items()
        ],
        rated_sentences=rubric.get("rated_sentences", 0),
        ratings=rubric.get("dimensions", {}),
    )


def _persona_of(name: str, persona_ids: list[str]) -> str | None:
    return next((pid for pid in persona_ids if name.startswith(f"{pid}_")), None)


def load_results(folder: Path, persona_ids: list[str]) -> EvaluationResults:
    """Read every `*report*.json` in the folder; the evaluators' formats tell the kinds apart."""
    results = EvaluationResults(retrieval=[], chat=[], voice=[], unreadable=[])
    for path in sorted(folder.glob("*report*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            base = {
                "name": path.stem,
                "persona_id": _persona_of(path.stem, persona_ids),
                "saved_at": datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc),
            }
            if "modes" in data:
                results.retrieval.append(_retrieval_report(base, data))
            elif "experiments" in data:
                results.chat.append(_chat_report(base, data))
            elif "benchmark" in data:
                results.voice.append(_voice_report(base, data))
            else:
                results.unreadable.append(path.stem)
        # One half-written or hand-edited file must not hide the others.
        except (OSError, ValueError, KeyError, TypeError, AttributeError, StopIteration):
            results.unreadable.append(path.stem)
    for reports in (results.retrieval, results.chat, results.voice):
        reports.sort(key=lambda report: report.saved_at, reverse=True)
    return results


@router.get("/results", response_model=EvaluationResults)
def evaluation_results(settings: Settings = Depends(get_chat_settings)) -> EvaluationResults:
    """Scores from the saved retrieval, chat, and voice evaluation reports."""
    persona_ids = [persona.persona_id for persona in get_persona_registry(settings)]
    return load_results(settings.evaluation_dir, persona_ids)
