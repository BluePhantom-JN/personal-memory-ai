import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';

// These mirror backend/app/schemas/evaluation.py. A null score was not measured.

export interface Report {
  name: string;
  persona_id: string | null;
  saved_at: string;
}

export interface RetrievalReport extends Report {
  total_questions: number;
  answerable_questions: number;
  unanswerable_questions: number;
  indexed_points: number | null;
  modes: {
    mode: string;
    recall_at_5: number | null;
    mrr: number | null;
    abstention_rate: number | null;
  }[];
}

export interface ChatReport extends Report {
  provider: string | null;
  model: string | null;
  total_questions: number;
  answerable_questions: number;
  unanswerable_questions: number;
  identity_questions: number;
  experiments: {
    experiment: string;
    grounded_rate: number | null;
    expected_source_hit_rate: number | null;
    abstention_accuracy: number | null;
    identity_disclosure_rate: number | null;
    ungrounded_claim_rate: number | null;
    avg_latency_ms: number | null;
  }[];
}

export interface VoiceReport extends Report {
  synthetic: boolean;
  backends: string[];
  total_sentences: number;
  passed_sentences: number;
  languages: { language: string; total: number; passed: number; avg_latency_sec: number | null }[];
  rated_sentences: number;
  ratings: Record<string, number | null>;
}

export interface EvaluationResults {
  retrieval: RetrievalReport[];
  chat: ChatReport[];
  voice: VoiceReport[];
  unreadable: string[];
}

@Injectable({ providedIn: 'root' })
export class EvaluationApi {
  private readonly http = inject(HttpClient);

  results(): Observable<EvaluationResults> {
    return this.http.get<EvaluationResults>('/api/v1/evaluation/results');
  }
}
