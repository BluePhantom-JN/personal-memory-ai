import { HttpClient, HttpErrorResponse } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable, map } from 'rxjs';

/** Mirrors `ChatLanguage` in backend/app/schemas/chat.py. */
export type ChatLanguage = 'auto' | 'ta' | 'en' | 'ta-en';

/** Mirrors `ChatSource` in backend/app/schemas/chat.py. */
export interface ChatSource {
  conversation_id: string;
  segment_id: string;
  segment_ids: string[];
  start_time: number | null;
  end_time: number | null;
  date: string | null;
  time: string | null;
  speaker: string | null;
  snippet: string;
  memory_type: 'verified' | 'derived' | 'uncertain' | 'generated';
  source_verified: boolean;
}

/** The fields of `ChatResponse` this screen uses. */
export interface ChatResponse {
  chat_id: string;
  session_id: string;
  reply: string;
  detected_language: string;
  abstained: boolean;
  sources: ChatSource[];
}

/** The fields of `VoiceChatResponse` this screen uses. */
export interface VoiceChatResponse {
  transcript: string;
  detected_language: string;
  asr_backend: string;
  ai_text: string;
  sources: ChatSource[];
  responder_mode: string;
  synthesized_audio_url: string;
  tts_backend: string;
}

/** The fields of `VoiceSynthesizeResponse` this screen uses. */
export interface SynthesizeResponse {
  synthesized_audio_url: string;
  backend: string;
}

/** The fields of a stored turn this screen uses (`TurnRecord`). */
export interface Turn {
  segment_id: string;
  speaker: string | null;
  text_original: string;
}

export interface Health {
  status: string;
  services: Record<string, { status: string }>;
}

const API = '/api/v1';

@Injectable({ providedIn: 'root' })
export class ChatApi {
  private readonly http = inject(HttpClient);

  send(
    message: string,
    language: ChatLanguage,
    sessionId: string | null,
  ): Observable<ChatResponse> {
    return this.http.post<ChatResponse>(`${API}/chat`, {
      message,
      language,
      session_id: sessionId,
    });
  }

  sendVoice(audio: Blob, language: ChatLanguage): Observable<VoiceChatResponse> {
    const form = new FormData();
    form.append('audio', audio, audio.type.includes('mp4') ? 'voice.m4a' : 'voice.webm');
    form.append('language', language);
    return this.http.post<VoiceChatResponse>(`${API}/chat/voice`, form);
  }

  synthesize(text: string, language: string): Observable<SynthesizeResponse> {
    const known = ['ta', 'en', 'ta-en'].includes(language);
    return this.http.post<SynthesizeResponse>(`${API}/voice/synthesize`, {
      text,
      language: known ? language : 'auto',
    });
  }

  /** All turns of one recorded conversation, in order. */
  turns(conversationId: string): Observable<Turn[]> {
    return this.http
      .get<{ turns: Turn[] }>(`${API}/conversations/${encodeURIComponent(conversationId)}`)
      .pipe(map((conversation) => conversation.turns));
  }

  health(): Observable<Health> {
    return this.http.get<Health>(`${API}/health`);
  }
}

/** Turn a failed request into a sentence that says what to do next. */
export function describeError(error: unknown): string {
  if (error instanceof HttpErrorResponse) {
    const detail = (error.error as { detail?: unknown } | null)?.detail;
    if (typeof detail === 'string' && detail) {
      return detail;
    }
    // The dev proxy answers with an empty 5xx when nothing listens on port 8000.
    if (error.status === 0 || error.status >= 500) {
      return 'The backend did not answer. Check that it is running on 127.0.0.1:8000, then try again.';
    }
    return `The backend rejected the request (HTTP ${error.status}).`;
  }
  return error instanceof Error ? error.message : 'Something went wrong. Try again.';
}
