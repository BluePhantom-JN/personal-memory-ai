import { DatePipe } from '@angular/common';
import { Component, computed, inject, signal } from '@angular/core';

import { describeError } from '../core/chat-api';
import { EvaluationApi, EvaluationResults, Report } from '../core/evaluation-api';
import { ScoreTable, chatTable, retrievalTable, voiceTable } from './score-tables';

interface Section {
  id: 'retrieval' | 'chat' | 'voice';
  title: string;
  reports: Report[];
  report: Report | undefined;
  table: ScoreTable | undefined;
}

@Component({
  selector: 'app-evaluation',
  imports: [DatePipe],
  templateUrl: './evaluation.html',
  styleUrl: './evaluation.scss',
})
export class Evaluation {
  private readonly api = inject(EvaluationApi);

  protected readonly results = signal<EvaluationResults | null>(null);
  protected readonly loading = signal(false);
  protected readonly error = signal('');
  /** Report name chosen in each section; the newest one is shown until then. */
  private readonly chosen = signal<Partial<Record<Section['id'], string>>>({});

  protected readonly sections = computed<Section[]>(() => {
    const results = this.results();
    return results
      ? [
          this.section('retrieval', 'Memory search', results.retrieval, retrievalTable),
          this.section('chat', 'Chat answers', results.chat, chatTable),
          this.section('voice', 'Voice', results.voice, voiceTable),
        ]
      : [];
  });

  constructor() {
    this.load();
  }

  protected load(): void {
    this.loading.set(true);
    this.api.results().subscribe({
      next: (results) => {
        this.results.set(results);
        this.error.set('');
        this.loading.set(false);
      },
      error: (error) => {
        this.error.set(describeError(error));
        this.loading.set(false);
      },
    });
  }

  protected choose(id: Section['id'], name: string): void {
    this.chosen.update((chosen) => ({ ...chosen, [id]: name }));
  }

  private section<T extends Report>(
    id: Section['id'],
    title: string,
    reports: T[],
    toTable: (report: T) => ScoreTable,
  ): Section {
    const report = reports.find((r) => r.name === this.chosen()[id]) ?? reports[0];
    return { id, title, reports, report, table: report && toTable(report) };
  }
}
