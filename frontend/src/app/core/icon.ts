import { Component, computed, input } from '@angular/core';

/** Outlines on a 24 x 24 grid. */
const PATHS = {
  send: 'M4 12 3 4l18 8-18 8 1-8Zm0 0h8',
  mic: 'M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3ZM5 11v1a7 7 0 0 0 14 0v-1M12 19v3',
  play: 'M7 4v16l13-8L7 4Z',
  stop: 'M6 6h12v12H6Z',
  quote: 'M4 5h16v12H9l-5 4V5Zm4 4h8M8 13h5',
  compose: 'M12 5H5v14h14v-7M9 15l1-4 9-9 3 3-9 9-4 1Z',
  close: 'M6 6l12 12M18 6 6 18',
} as const;

export type IconName = keyof typeof PATHS;

/** A decorative icon; the button around it must carry the words. */
@Component({
  selector: 'app-icon',
  template: `
    <svg viewBox="0 0 24 24" aria-hidden="true">
      <path [attr.d]="path()" />
    </svg>
  `,
  styles: `
    :host {
      display: inline-flex;
    }
    svg {
      width: 20px;
      height: 20px;
      fill: none;
      stroke: currentColor;
      stroke-width: 1.8;
      stroke-linecap: round;
      stroke-linejoin: round;
    }
  `,
})
export class Icon {
  readonly name = input.required<IconName>();
  protected readonly path = computed(() => PATHS[this.name()]);
}
