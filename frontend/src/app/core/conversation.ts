import { Injectable, computed, inject, signal } from '@angular/core';
import { Subscription } from 'rxjs';

import { ChatApi, ChatLanguage, ChatSource, describeError } from './chat-api';
import { ReplyPart, parseReply, spokenText } from './citations';

export interface UserMessage {
  id: number;
  role: 'user';
  /** When it was sent (ms). Missing in conversations saved by older versions. */
  at?: number;
  text: string;
  /** Spoken rather than typed. */
  voice: boolean;
  /** Why this message got no answer. */
  error?: string;
}

export interface AssistantMessage {
  id: number;
  role: 'assistant';
  at?: number;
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

/** One persona's conversation. Threads never share messages or a backend session. */
interface Thread {
  sessionId: string | null;
  messages: Message[];
  waiting: boolean;
  /** Replies that arrived while another persona was open. */
  unread?: number;
}

interface Saved {
  personaId: string;
  threads: Record<string, Thread>;
}

const STORAGE_KEY = 'mother-ai-chat';
const DEFAULT_PERSONA = 'mother';
const EMPTY: Thread = { sessionId: null, messages: [], waiting: false };

/**
 * The open conversation of each persona. They are kept in sessionStorage: they survive a
 * reload, and the browser drops them when the tab closes, so private text does not stay in
 * the profile.
 */
@Injectable({ providedIn: 'root' })
export class Conversation {
  private readonly api = inject(ChatApi);

  private readonly activeId = signal(DEFAULT_PERSONA);
  private readonly threads = signal<Record<string, Thread>>({});
  private readonly thread = computed(() => this.threads()[this.activeId()] ?? EMPTY);

  readonly personaId = this.activeId.asReadonly();
  readonly messages = computed(() => this.thread().messages);
  readonly waiting = computed(() => this.thread().waiting);

  private nextId = 1;
  private readonly requests = new Map<string, Subscription>();

  constructor() {
    this.restore();
  }

  /** Show another persona. An answer still on its way arrives in the thread that asked. */
  switchTo(personaId: string): void {
    this.activeId.set(personaId);
    if (this.threads()[personaId]?.unread) {
      this.patch(personaId, { unread: 0 });
    }
    this.save();
  }

  /** What a contact list shows about one persona. */
  latest(personaId: string): { text: string; at?: number; waiting: boolean; unread: number } {
    const { messages, waiting, unread = 0 } = this.threads()[personaId] ?? EMPTY;
    const last = messages.at(-1);
    let text = '';
    if (last?.role === 'user') {
      text = `You: ${last.text || 'Voice message'}`;
    } else if (last) {
      text = spokenText(last.parts);
    }
    return { text, at: last?.at, waiting, unread };
  }

  sendText(text: string, language: ChatLanguage): void {
    const persona = this.activeId();
    const message: UserMessage = { id: this.nextId++, role: 'user', text, voice: false };
    this.add(persona, message);
    this.ask(persona, message, language);
  }

  /** Ask again after a failure, keeping the message where it is. */
  retry(message: UserMessage, language: ChatLanguage): void {
    const persona = this.activeId();
    this.update(persona, message.id, { error: undefined });
    this.ask(persona, message, language);
  }

  sendVoice(audio: Blob, language: ChatLanguage, persona = this.activeId()): void {
    const id = this.nextId++;
    this.add(persona, { id, role: 'user', text: '', voice: true });
    this.patch(persona, { waiting: true });
    const request = this.api.sendVoice(persona, audio, language).subscribe({
      next: (res) => {
        this.patch(persona, { waiting: false });
        if (res.asr_backend === 'local_fallback') {
          // That backend returns a fixed sample sentence, not what was said.
          this.update(persona, id, {
            error:
              'Speech recognition is not set up, so your words could not be read. ' +
              'Set VOICE_ASR_COLAB_URL or install faster-whisper, then restart the backend.',
          });
          return;
        }
        this.update(persona, id, { text: res.transcript });
        this.addReply(persona, {
          parts: parseReply(res.ai_text, res.sources),
          sources: res.sources,
          language: res.detected_language,
          abstained: false,
          audioUrl: res.synthesized_audio_url,
          audioIsTestTone: res.tts_backend === 'local_fallback',
          placeholder: res.responder_mode === 'phase3_placeholder',
        });
      },
      error: (error) => this.fail(persona, id, error),
    });
    this.requests.set(persona, request);
  }

  setAudio(persona: string, id: number, audioUrl: string, audioIsTestTone: boolean): void {
    this.update(persona, id, { audioUrl, audioIsTestTone });
  }

  /** Clear the open conversation and start a new backend session. Other personas keep theirs. */
  reset(): void {
    const persona = this.activeId();
    this.requests.get(persona)?.unsubscribe();
    this.threads.update(({ [persona]: _, ...others }) => others);
    this.save();
  }

  private ask(persona: string, message: UserMessage, language: ChatLanguage): void {
    this.patch(persona, { waiting: true });
    const sessionId = this.threads()[persona].sessionId;
    const request = this.api.send(persona, message.text, language, sessionId).subscribe({
      next: (res) => {
        this.patch(persona, { waiting: false, sessionId: res.session_id });
        this.addReply(persona, {
          parts: parseReply(res.reply, res.sources),
          sources: res.sources,
          language: res.detected_language,
          abstained: res.abstained,
        });
      },
      error: (error) => this.fail(persona, message.id, error),
    });
    this.requests.set(persona, request);
  }

  private fail(persona: string, id: number, error: unknown): void {
    this.patch(persona, { waiting: false });
    this.update(persona, id, { error: describeError(error) });
  }

  private addReply(persona: string, reply: Omit<AssistantMessage, 'id' | 'role'>): void {
    this.add(persona, { id: this.nextId++, role: 'assistant', ...reply });
    if (persona !== this.activeId()) {
      this.patch(persona, { unread: (this.threads()[persona].unread ?? 0) + 1 });
    }
    this.save();
  }

  private add(persona: string, message: Message): void {
    const messages = this.threads()[persona]?.messages ?? [];
    this.patch(persona, { messages: [...messages, { ...message, at: Date.now() }] });
  }

  private update(
    persona: string,
    id: number,
    change: Partial<UserMessage> | Partial<AssistantMessage>,
  ): void {
    const thread = this.threads()[persona];
    if (!thread) {
      return; // the conversation was cleared in the meantime
    }
    this.patch(persona, {
      messages: thread.messages.map((message) =>
        message.id === id ? ({ ...message, ...change } as Message) : message,
      ),
    });
    this.save();
  }

  private patch(persona: string, change: Partial<Thread>): void {
    this.threads.update((all) => ({
      ...all,
      [persona]: { ...(all[persona] ?? EMPTY), ...change },
    }));
  }

  private save(): void {
    const saved: Saved = { personaId: this.activeId(), threads: this.threads() };
    try {
      if (saved.personaId === DEFAULT_PERSONA && !Object.keys(saved.threads).length) {
        sessionStorage.removeItem(STORAGE_KEY);
      } else {
        sessionStorage.setItem(STORAGE_KEY, JSON.stringify(saved));
      }
    } catch {
      // Storage is full or disabled; the conversation still works until a reload.
    }
  }

  private restore(): void {
    try {
      const saved = JSON.parse(sessionStorage.getItem(STORAGE_KEY) ?? 'null') as Saved | null;
      if (!saved?.threads) {
        return;
      }
      for (const thread of Object.values(saved.threads)) {
        thread.waiting = false; // a reload drops the request
        this.nextId = Math.max(this.nextId, ...thread.messages.map((m) => m.id + 1));
      }
      this.threads.set(saved.threads);
      this.activeId.set(saved.personaId);
    } catch {
      sessionStorage.removeItem(STORAGE_KEY);
    }
  }
}
