"""Pydantic v2 data contracts for the evaluation dashboard."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel


class ReportBase(BaseModel):
    """What is known about every saved report. No question or answer text is included."""

    name: str  # file name without .json
    persona_id: str | None  # from a "<persona_id>_" file name prefix; None when not stated
    saved_at: datetime


class RetrievalModeScores(BaseModel):
    mode: str
    recall_at_5: float | None
    mrr: float | None
    abstention_rate: float | None


class RetrievalReport(ReportBase):
    total_questions: int
    answerable_questions: int
    unanswerable_questions: int
    indexed_points: int | None
    modes: list[RetrievalModeScores]


class ChatExperimentScores(BaseModel):
    """A rate is None when the test set had no question of the kind it measures."""

    experiment: str
    grounded_rate: float | None
    expected_source_hit_rate: float | None
    abstention_accuracy: float | None
    identity_disclosure_rate: float | None
    ungrounded_claim_rate: float | None
    avg_latency_ms: float | None


class ChatReport(ReportBase):
    provider: str | None
    model: str | None
    total_questions: int
    answerable_questions: int
    unanswerable_questions: int
    identity_questions: int
    experiments: list[ChatExperimentScores]


class VoiceLanguageScores(BaseModel):
    language: str
    total: int
    passed: int
    avg_latency_sec: float | None


class VoiceReport(ReportBase):
    synthetic: bool
    backends: list[str]
    total_sentences: int
    passed_sentences: int
    languages: list[VoiceLanguageScores]
    rated_sentences: int
    ratings: dict[str, float | None]


class EvaluationResults(BaseModel):
    """Saved reports by kind, newest first."""

    retrieval: list[RetrievalReport]
    chat: list[ChatReport]
    voice: list[VoiceReport]
    unreadable: list[str]  # names of report files that could not be read
