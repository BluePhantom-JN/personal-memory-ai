import {
  Component,
  DestroyRef,
  ElementRef,
  computed,
  effect,
  inject,
  signal,
  viewChild,
} from '@angular/core';
import { firstValueFrom } from 'rxjs';

import {
  ChatApi,
  ChatLanguage,
  Persona,
  audioUrlWithPersona,
  describeError,
} from '../core/chat-api';
import { spokenText } from '../core/citations';
import { AssistantMessage, Conversation, Message, UserMessage } from '../core/conversation';
import { Icon } from '../core/icon';
import { dayLabel, timeLabel } from '../core/message-time';
import { VoiceRecorder } from '../core/voice-recorder';
import { ContactList } from './contact-list';
import { SourcePanel } from './source-panel';

/** `VoiceSynthesizeRequest.text` limit in backend/app/schemas/voice.py. */
const MAX_SPOKEN_CHARS = 2000;

@Component({
  selector: 'app-chat',
  imports: [ContactList, Icon, SourcePanel],
  templateUrl: './chat.html',
  styleUrl: './chat.scss',
})
export class Chat {
  private readonly api = inject(ChatApi);
  protected readonly conversation = inject(Conversation);
  protected readonly recorder = inject(VoiceRecorder);

  protected readonly draft = signal('');
  protected readonly language = signal<ChatLanguage>('auto');
  /** Problems that do not belong to one message, such as a blocked microphone. */
  protected readonly notice = signal('');
  protected readonly offline = signal('');
  protected readonly open = signal<{ messageId: number; source: number | null } | null>(null);
  protected readonly playing = signal<number | null>(null);
  protected readonly preparing = signal<number | null>(null);
  private readonly startingMic = signal(false);

  protected readonly busy = computed(() => this.conversation.waiting() || this.startingMic());
  protected readonly canSend = computed(() => !this.busy() && this.draft().trim().length > 0);
  protected readonly openSources = computed(() => {
    const id = this.open()?.messageId;
    const message = this.conversation.messages().find((m) => m.id === id);
    return message?.role === 'assistant' ? message.sources : null;
  });

  /** Messages with the date to show above them, and whether they start a new group. */
  protected readonly rows = computed(() => {
    const messages = this.conversation.messages();
    return messages.map((message, i) => {
      const previous = messages[i - 1];
      const day = message.at ? dayLabel(message.at) : '';
      const newDay = day !== '' && day !== (previous?.at ? dayLabel(previous.at) : '');
      return {
        message,
        day: newDay ? day : '',
        first: newDay || previous?.role !== message.role,
      };
    });
  });
  protected readonly timeLabel = timeLabel;

  /** Empty until the backend answers. */
  protected readonly personas = signal<Persona[]>([]);
  protected readonly persona = computed<Persona>(() => {
    const id = this.conversation.personaId();
    return (
      this.personas().find((p) => p.persona_id === id) ?? {
        persona_id: id,
        display_name: id,
        subtitle: '',
        primary_speaker: id,
        example_prompts: [],
        is_default: false,
        has_reference_voice: false,
      }
    );
  });

  /** Position in the contact list, which decides the avatar colour. */
  protected readonly personaIndex = computed(() =>
    Math.max(0, this.personas().indexOf(this.persona())),
  );

  private readonly input = viewChild.required<ElementRef<HTMLTextAreaElement>>('input');
  private readonly log = viewChild.required<ElementRef<HTMLElement>>('log');
  private readonly audio = new Audio();
  private opener: HTMLElement | null = null;

  constructor() {
    this.audio.onended = () => this.playing.set(null);
    this.checkHealth();
    this.loadPersonas();

    // Keep the newest message in view.
    effect(() => {
      this.conversation.messages().length;
      this.conversation.waiting();
      this.personas(); // on a phone, the contact row takes height from the chat
      setTimeout(() => {
        const log = this.log().nativeElement;
        log.scrollTop = log.scrollHeight;
      });
    });

    inject(DestroyRef).onDestroy(() => {
      this.stopAudio();
      this.recorder.cancel();
    });
  }

  protected send(): void {
    if (!this.canSend()) {
      return;
    }
    this.notice.set('');
    this.conversation.sendText(this.draft().trim(), this.language());
    this.draft.set('');
    this.input().nativeElement.focus();
  }

  protected onEnter(event: Event): void {
    const key = event as KeyboardEvent;
    // Enter also picks a word in Tamil input methods; do not send then.
    if (key.isComposing) {
      return;
    }
    key.preventDefault();
    this.send();
  }

  protected useExample(text: string): void {
    this.draft.set(text);
    this.input().nativeElement.focus();
  }

  protected retry(message: UserMessage): void {
    this.conversation.retry(message, this.language());
    this.checkHealth();
    if (!this.personas().length) {
      this.loadPersonas();
    }
  }

  protected newConversation(): void {
    this.interrupt();
    this.conversation.reset();
    this.input().nativeElement.focus();
  }

  protected switchPersona(id: string): void {
    if (id === this.conversation.personaId()) {
      return;
    }
    this.interrupt();
    this.conversation.switchTo(id);
  }

  protected async startRecording(): Promise<void> {
    this.stopAudio();
    this.notice.set('');
    this.startingMic.set(true);
    const persona = this.conversation.personaId();
    try {
      await this.recorder.start();
      if (persona !== this.conversation.personaId()) {
        this.recorder.cancel(); // switched while the browser asked for permission
      }
    } catch (error) {
      this.notice.set(describeError(error));
    } finally {
      this.startingMic.set(false);
    }
  }

  protected async sendRecording(): Promise<void> {
    const persona = this.conversation.personaId();
    const clip = await this.recorder.stop();
    this.conversation.sendVoice(clip, this.language(), persona);
  }

  protected async togglePlay(message: AssistantMessage): Promise<void> {
    if (this.playing() === message.id) {
      this.stopAudio();
      return;
    }
    this.stopAudio();
    this.notice.set('');
    const persona = this.conversation.personaId();
    try {
      let url = message.audioUrl;
      if (!url) {
        const text = spokenText(message.parts);
        if (text.length > MAX_SPOKEN_CHARS) {
          throw new Error('This reply is too long to read aloud.');
        }
        this.preparing.set(message.id);
        const speech = await firstValueFrom(this.api.synthesize(persona, text, message.language));
        url = speech.synthesized_audio_url;
        this.conversation.setAudio(persona, message.id, url, speech.backend === 'local_fallback');
        if (this.preparing() !== message.id) {
          return; // stopped or replaced while the audio was being made
        }
      }
      this.audio.src = audioUrlWithPersona(url, persona);
      this.playing.set(message.id);
      await this.audio.play();
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') {
        return; // stopped before it started
      }
      if (persona !== this.conversation.personaId()) {
        return;
      }
      this.playing.set(null);
      this.notice.set(
        error instanceof DOMException
          ? 'The audio could not be played. It may have been deleted from the backend.'
          : describeError(error),
      );
    } finally {
      if (this.preparing() === message.id) {
        this.preparing.set(null);
      }
    }
  }

  protected showSources(message: Message, source: number | null, event: Event): void {
    this.opener = event.currentTarget as HTMLElement;
    this.open.set({ messageId: message.id, source });
  }

  protected closeSources(): void {
    this.open.set(null);
    this.opener?.focus();
  }

  protected clock(seconds: number): string {
    return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, '0')}`;
  }

  private stopAudio(): void {
    this.audio.pause();
    this.playing.set(null);
    this.preparing.set(null);
  }

  /** Stop everything that belongs to the conversation on screen. */
  private interrupt(): void {
    this.stopAudio();
    this.recorder.cancel();
    this.open.set(null);
    this.notice.set('');
  }

  private loadPersonas(): void {
    this.api.personas().subscribe({
      next: (personas) => {
        this.personas.set(personas);
        // The persona of a restored tab may have been removed from the registry.
        if (!personas.some((p) => p.persona_id === this.conversation.personaId())) {
          this.switchPersona((personas.find((p) => p.is_default) ?? personas[0]).persona_id);
        }
      },
      error: () => undefined, // the health check already says that the backend is down
    });
  }

  private checkHealth(): void {
    this.api.health().subscribe({
      next: ({ services }) => {
        const down = Object.keys(services).filter((name) => services[name].status !== 'ok');
        this.offline.set(
          down.length
            ? `Memories cannot be searched: ${down.join(' and ')} not reachable. Start Docker Desktop and the database containers.`
            : '',
        );
      },
      error: (error) => this.offline.set(describeError(error)),
    });
  }
}
