import { Component, ElementRef, effect, inject, input, output, signal } from '@angular/core';

import { ChatApi, ChatSource, Turn } from '../core/chat-api';
import { Icon } from '../core/icon';

@Component({
  imports: [Icon],
  selector: 'app-source-panel',
  templateUrl: './source-panel.html',
  styleUrl: './source-panel.scss',
  host: { role: 'complementary', 'aria-label': 'Sources', '(keydown.escape)': 'closed.emit()' },
})
export class SourcePanel {
  readonly sources = input.required<ChatSource[]>();
  readonly personaId = input.required<string>();
  /** Speaker label of the persona, shown in its own colour. */
  readonly primarySpeaker = input.required<string>();
  /** The source to bring into view, when opened from a citation. */
  readonly selected = input<number | null>(null);
  readonly closed = output<void>();

  private readonly api = inject(ChatApi);
  /** Turns of each cited conversation, once loaded. Two personas can share an ID. */
  private readonly turns = signal<Record<string, Turn[]>>({});
  private readonly host = inject<ElementRef<HTMLElement>>(ElementRef);

  constructor() {
    effect((onCleanup) => {
      const persona = this.personaId();
      const ids = new Set(this.sources().map((source) => source.conversation_id));
      // On failure the snippet stays; it is part of the reply itself.
      const requests = [...ids].map((id) =>
        this.api.turns(persona, id).subscribe({
          next: (turns) => this.turns.update((all) => ({ ...all, [`${persona}/${id}`]: turns })),
          error: () => undefined,
        }),
      );
      onCleanup(() => requests.forEach((request) => request.unsubscribe()));
    });

    effect(() => {
      this.sources();
      const index = this.selected();
      queueMicrotask(() => {
        const target = index === null ? 'button' : `[data-source="${index}"]`;
        const element = this.host.nativeElement.querySelector<HTMLElement>(target);
        element?.focus({ preventScroll: true });
        element?.scrollIntoView?.({ block: 'nearest' });
      });
    });
  }

  /**
   * Every turn the source covers. `snippet` holds only the first one, while the reply
   * may quote any of them.
   */
  protected cited(source: ChatSource): Turn[] {
    const loaded = this.turns()[`${this.personaId()}/${source.conversation_id}`] ?? [];
    const turns = loaded.filter((turn) => source.segment_ids.includes(turn.segment_id));
    return turns.length
      ? turns
      : [{ segment_id: source.segment_id, speaker: source.speaker, text_original: source.snippet }];
  }

  protected speaker(turn: Turn): string {
    const name = turn.speaker?.trim();
    return name ? name[0].toUpperCase() + name.slice(1) : 'Unknown speaker';
  }

  protected when(source: ChatSource): string {
    const parts = [source.date, source.time].filter(Boolean);
    if (source.start_time !== null) {
      const end = source.end_time === null ? '' : `–${clock(source.end_time)}`;
      parts.push(`${clock(source.start_time)}${end} in the recording`);
    }
    return parts.join(', ') || 'No date recorded';
  }

  protected isVerified(source: ChatSource): boolean {
    return source.source_verified && source.memory_type === 'verified';
  }
}

function clock(seconds: number): string {
  const total = Math.floor(seconds);
  const hours = Math.floor(total / 3600);
  const minutes = Math.floor((total % 3600) / 60);
  const rest = String(total % 60).padStart(2, '0');
  return hours ? `${hours}:${String(minutes).padStart(2, '0')}:${rest}` : `${minutes}:${rest}`;
}
