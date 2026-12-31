import { Component, inject, input, output } from '@angular/core';

import { Persona } from '../core/chat-api';
import { Conversation } from '../core/conversation';
import { dayLabel, timeLabel } from '../core/message-time';

/** The people to talk with, each with their latest message. */
@Component({
  selector: 'app-contact-list',
  template: `
    <h2>Chats</h2>
    <ul>
      @for (person of personas(); track person.persona_id) {
        @let latest = conversation.latest(person.persona_id);
        <li>
          <button
            type="button"
            class="contact"
            [attr.aria-pressed]="person.persona_id === selected()"
            (click)="picked.emit(person.persona_id)"
          >
            <span class="avatar" [class.alt]="$index % 2" aria-hidden="true">{{
              person.display_name.charAt(0)
            }}</span>
            <span class="name">{{ person.display_name }}</span>
            <span class="when">{{ latest.at ? when(latest.at) : '' }}</span>
            <span class="preview" [class.typing]="latest.waiting">{{
              latest.waiting ? 'typing…' : latest.text || 'No messages yet'
            }}</span>
            @if (latest.unread) {
              <span class="unread">{{ latest.unread }}<span class="hidden"> unread</span></span>
            }
          </button>
        </li>
      }
    </ul>
  `,
  styleUrl: './contact-list.scss',
})
export class ContactList {
  readonly personas = input.required<Persona[]>();
  readonly selected = input.required<string>();
  readonly picked = output<string>();
  protected readonly conversation = inject(Conversation);

  protected when(at: number): string {
    const day = dayLabel(at);
    return day === 'Today' ? timeLabel(at) : day;
  }
}
