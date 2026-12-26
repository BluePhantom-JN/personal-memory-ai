import { Injectable, signal } from '@angular/core';

/** Records one microphone clip at a time. Audio stays in memory until it is sent. */
@Injectable({ providedIn: 'root' })
export class VoiceRecorder {
  readonly recording = signal(false);
  readonly seconds = signal(0);

  private recorder: MediaRecorder | null = null;
  private timer: ReturnType<typeof setInterval> | undefined;

  async start(): Promise<void> {
    if (!navigator.mediaDevices || typeof MediaRecorder === 'undefined') {
      throw new Error(
        'This browser cannot record audio here. Open the app at http://127.0.0.1:4200.',
      );
    }
    let stream: MediaStream;
    try {
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
    } catch (error) {
      const blocked = error instanceof DOMException && error.name === 'NotAllowedError';
      throw new Error(
        blocked
          ? 'Microphone access is blocked. Allow it in the browser’s site settings, then try again.'
          : 'No microphone could be opened. Check that one is connected and not in use.',
      );
    }
    this.recorder = new MediaRecorder(stream);
    this.recorder.start();
    this.seconds.set(0);
    this.recording.set(true);
    this.timer = setInterval(() => this.seconds.update((s) => s + 1), 1000);
  }

  /** Stop and return the clip. */
  stop(): Promise<Blob> {
    const recorder = this.recorder;
    if (!recorder) {
      return Promise.reject(new Error('Nothing is being recorded.'));
    }
    return new Promise((resolve) => {
      const chunks: Blob[] = [];
      recorder.ondataavailable = (event) => chunks.push(event.data);
      recorder.onstop = () => resolve(new Blob(chunks, { type: recorder.mimeType }));
      this.release();
    });
  }

  /** Stop and throw the clip away. */
  cancel(): void {
    this.release();
  }

  private release(): void {
    clearInterval(this.timer);
    this.recording.set(false);
    const recorder = this.recorder;
    this.recorder = null;
    if (recorder) {
      recorder.stop();
      recorder.stream.getTracks().forEach((track) => track.stop());
    }
  }
}
