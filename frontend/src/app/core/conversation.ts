import { Injectable, inject, signal } from '@angular/core';
import { Subscription } from 'rxjs';

import { ChatApi, ChatLanguage, ChatSource, describeError } from './chat-api';
import { ReplyPart, parseReply } from './citations';

export interface UserMessage {
  id: number;
  role: 'user';
  text: string;
  /** Spoken rather than typed. */
  voice: boolean;
  /** Why this message got no answer. */
  error?: string;
}

export interface AssistantMessage {
  id: number;
  role: 'assistant';
  parts: ReplyPart[];
  sources: ChatSource[];
  language: string;
  abstained: boolean;
  audioUrl?: string;
  /** The audio is a test tone, because no voice model is connected. */
  audioIsTestTone?: boolean;
  /** The voice route answered without looking at any memories. */
  placeholder?: boolean;
}

export type Message = UserMessage | AssistantMessage;

interface Saved {
  sessionId: string | null;
  messages: Message[];
}

const STORAGE_KEY = 'mother-ai-chat';

/**
 * The open conversation. It is kept in sessionStorage: it survives a reload, and the
 * browser drops it when the tab closes, so private text does not stay in the profile.
 */
@Injectable({ providedIn: 'root' })
export class Conversation {
  private readonly api = inject(ChatApi);

  readonly messages = signal<Message[]>([]);
  readonly waiting = signal(false);

  private sessionId: string | null = null;
  private nextId = 1;
  private request: Subscription | undefined;

  constructor() {
    this.restore();
  }

  sendText(text: string, language: ChatLanguage): void {
    const message: UserMessage = { id: this.nextId++, role: 'user', text, voice: false };
    this.messages.update((all) => [...all, message]);
    this.ask(message, language);
  }

  /** Ask again after a failure, keeping the message where it is. */
  retry(message: UserMessage, language: ChatLanguage): void {
    this.update(message.id, { error: undefined });
    this.ask(message, language);
  }

  sendVoice(audio: Blob, language: ChatLanguage): void {
    const id = this.nextId++;
    this.messages.update((all) => [...all, { id, role: 'user', text: '', voice: true }]);
    this.waiting.set(true);
    this.request = this.api.sendVoice(audio, language).subscribe({
      next: (res) => {
        this.waiting.set(false);
        if (res.asr_backend === 'local_fallback') {
          // That backend returns a fixed sample sentence, not what was said.
          this.update(id, {
            error:
              'Speech recognition is not set up, so your words could not be read. ' +
              'Set VOICE_ASR_COLAB_URL or install faster-whisper, then restart the backend.',
          });
          return;
        }
        this.update(id, { text: res.transcript });
        this.addReply({
          parts: parseReply(res.ai_text, res.sources),
          sources: res.sources,
          language: res.detected_language,
          abstained: false,
          audioUrl: res.synthesized_audio_url,
          audioIsTestTone: res.tts_backend === 'local_fallback',
          placeholder: res.responder_mode === 'phase3_placeholder',
        });
      },
      error: (error) => this.fail(id, error),
    });
  }

  setAudio(id: number, audioUrl: string, audioIsTestTone: boolean): void {
    this.update(id, { audioUrl, audioIsTestTone });
  }

  /** Clear the screen and start a new backend session. */
  reset(): void {
    this.request?.unsubscribe();
    this.waiting.set(false);
    this.sessionId = null;
    this.messages.set([]);
    sessionStorage.removeItem(STORAGE_KEY);
  }

  private ask(message: UserMessage, language: ChatLanguage): void {
    this.waiting.set(true);
    this.request = this.api.send(message.text, language, this.sessionId).subscribe({
      next: (res) => {
        this.waiting.set(false);
        this.sessionId = res.session_id;
        this.addReply({
          parts: parseReply(res.reply, res.sources),
          sources: res.sources,
          language: res.detected_language,
          abstained: res.abstained,
        });
      },
      error: (error) => this.fail(message.id, error),
    });
  }

  private fail(id: number, error: unknown): void {
    this.waiting.set(false);
    this.update(id, { error: describeError(error) });
  }

  private addReply(reply: Omit<AssistantMessage, 'id' | 'role'>): void {
    this.messages.update((all) => [...all, { id: this.nextId++, role: 'assistant', ...reply }]);
    this.save();
  }

  private update(id: number, change: Partial<UserMessage> | Partial<AssistantMessage>): void {
    this.messages.update((all) =>
      all.map((message) => (message.id === id ? ({ ...message, ...change } as Message) : message)),
    );
    this.save();
  }

  private save(): void {
    const saved: Saved = { sessionId: this.sessionId, messages: this.messages() };
    try {
      sessionStorage.setItem(STORAGE_KEY, JSON.stringify(saved));
    } catch {
      // Storage is full or disabled; the conversation still works until a reload.
    }
  }

  private restore(): void {
    try {
      const saved = JSON.parse(sessionStorage.getItem(STORAGE_KEY) ?? 'null') as Saved | null;
      if (saved) {
        this.sessionId = saved.sessionId;
        this.messages.set(saved.messages);
        this.nextId = Math.max(0, ...saved.messages.map((m) => m.id)) + 1;
      }
    } catch {
      sessionStorage.removeItem(STORAGE_KEY);
    }
  }
}
