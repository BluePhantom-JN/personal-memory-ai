import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { ComponentFixture, TestBed } from '@angular/core/testing';

import { EvaluationResults } from '../core/evaluation-api';
import { Evaluation } from './evaluation';

const retrieval = (name: string, persona_id: string | null, recall: number) => ({
  name,
  persona_id,
  saved_at: '2026-12-28T12:00:00Z',
  total_questions: 10,
  answerable_questions: 10,
  unanswerable_questions: 0,
  indexed_points: 3193,
  modes: [{ mode: 'hybrid', recall_at_5: recall, mrr: 0.785, abstention_rate: null }],
});

const RESULTS: EvaluationResults = {
  retrieval: [retrieval('mother_report', 'mother', 0.86), retrieval('old_report', null, 0)],
  chat: [],
  voice: [
    {
      name: 'voice_report',
      persona_id: null,
      saved_at: '2026-12-28T12:00:00Z',
      synthetic: true,
      backends: ['local_fallback'],
      total_sentences: 2,
      passed_sentences: 1,
      languages: [{ language: 'ta', total: 2, passed: 1, avg_latency_sec: 0.5 }],
      rated_sentences: 0,
      ratings: { naturalness: null },
    },
  ],
  unreadable: ['cut_report'],
};

describe('Evaluation', () => {
  let fixture: ComponentFixture<Evaluation>;
  let http: HttpTestingController;
  let page: HTMLElement;

  const request = () => http.expectOne('/api/v1/evaluation/results');
  const section = (index: number) => page.querySelectorAll('section')[index];

  beforeEach(() => {
    TestBed.configureTestingModule({
      imports: [Evaluation],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    http = TestBed.inject(HttpTestingController);
    fixture = TestBed.createComponent(Evaluation);
    page = fixture.nativeElement;
  });

  afterEach(() => http.verify());

  it('shows the newest report and tells a missing score from a real one', async () => {
    request().flush(RESULTS);
    await fixture.whenStable();
    const cells = [...section(0).querySelectorAll('td')].map((td) => td.textContent!.trim());
    expect(cells).toEqual(['86%', '0.79', 'Not measured']);
    expect(section(0).querySelector('.note')).toBeNull();
    expect(section(0).querySelectorAll('.fill').length).toBe(2);
  });

  it('switches to an older report and warns that its persona is unknown', async () => {
    request().flush(RESULTS);
    await fixture.whenStable();
    const select = section(0).querySelector('select')!;
    select.value = 'old_report';
    select.dispatchEvent(new Event('change'));
    await fixture.whenStable();
    expect(section(0).querySelector('td')!.textContent!.trim()).toBe('0%');
    expect(section(0).querySelector('.note')!.textContent).toContain('whose memories');
  });

  it('says when a kind has no report, audio is only a test tone, or a file is broken', async () => {
    request().flush(RESULTS);
    await fixture.whenStable();
    expect(section(1).textContent).toContain('No report yet');
    expect(section(2).textContent).toContain('test tones, not the cloned voice');
    expect(page.textContent).toContain('Could not read: cut_report');
  });

  it('explains a failed request and recovers on reload', async () => {
    request().flush(null, { status: 502, statusText: 'Bad Gateway' });
    await fixture.whenStable();
    expect(page.querySelector('.error')!.textContent).toContain('127.0.0.1:8000');
    page.querySelector<HTMLButtonElement>('.top button')!.click();
    request().flush(RESULTS);
    await fixture.whenStable();
    expect(page.querySelector('.error')).toBeNull();
    expect(page.querySelectorAll('section').length).toBe(3);
  });
});
