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

import { ChatApi, ChatLanguage, describeError } from '../core/chat-api';
import { spokenText } from '../core/citations';
import { AssistantMessage, Conversation, Message, UserMessage } from '../core/conversation';
import { VoiceRecorder } from '../core/voice-recorder';
import { SourcePanel } from './source-panel';

/** `VoiceSynthesizeRequest.text` limit in backend/app/schemas/voice.py. */
const MAX_SPOKEN_CHARS = 2000;

@Component({
  selector: 'app-chat',
  imports: [SourcePanel],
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

  protected readonly examples = [
    'What advice did Amma give me?',
    'அம்மா உடம்பு பத்தி என்ன சொன்னாங்க?',
    'Amma வேலை பத்தி என்ன advice சொன்னாங்க?',
  ];

  private readonly input = viewChild.required<ElementRef<HTMLTextAreaElement>>('input');
  private readonly log = viewChild.required<ElementRef<HTMLElement>>('log');
  private readonly audio = new Audio();
  private opener: HTMLElement | null = null;

  constructor() {
    this.audio.onended = () => this.playing.set(null);
    this.checkHealth();

    // Keep the newest message in view.
    effect(() => {
      this.conversation.messages().length;
      this.conversation.waiting();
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
  }

  protected newConversation(): void {
    this.stopAudio();
    this.recorder.cancel();
    this.open.set(null);
    this.notice.set('');
    this.conversation.reset();
    this.input().nativeElement.focus();
  }

  protected async startRecording(): Promise<void> {
    this.stopAudio();
    this.notice.set('');
    this.startingMic.set(true);
    try {
      await this.recorder.start();
    } catch (error) {
      this.notice.set(describeError(error));
    } finally {
      this.startingMic.set(false);
    }
  }

  protected async sendRecording(): Promise<void> {
    const clip = await this.recorder.stop();
    this.conversation.sendVoice(clip, this.language());
  }

  protected async togglePlay(message: AssistantMessage): Promise<void> {
    if (this.playing() === message.id) {
      this.stopAudio();
      return;
    }
    this.stopAudio();
    this.notice.set('');
    try {
      let url = message.audioUrl;
      if (!url) {
        const text = spokenText(message.parts);
        if (text.length > MAX_SPOKEN_CHARS) {
          throw new Error('This reply is too long to read aloud.');
        }
        this.preparing.set(message.id);
        const speech = await firstValueFrom(this.api.synthesize(text, message.language));
        url = speech.synthesized_audio_url;
        this.conversation.setAudio(message.id, url, speech.backend === 'local_fallback');
        if (this.preparing() !== message.id) {
          return; // stopped or replaced while the audio was being made
        }
      }
      this.audio.src = url;
      this.playing.set(message.id);
      await this.audio.play();
    } catch (error) {
      if (error instanceof DOMException && error.name === 'AbortError') {
        return; // stopped before it started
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
