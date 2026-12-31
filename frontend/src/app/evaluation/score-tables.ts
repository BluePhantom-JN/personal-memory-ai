import { ChatReport, Report, RetrievalReport, VoiceReport } from '../core/evaluation-api';

export interface Cell {
  text: string;
  /** 0 to 1, drawn as a bar. Null for values that are not a share, or not measured. */
  share: number | null;
}

export interface ScoreTable {
  facts: string[];
  notes: string[];
  columns: string[];
  rows: { label: string; hint: string; cells: Cell[] }[];
}

const NAMES: Record<string, string> = {
  hybrid: 'Hybrid',
  dense: 'Meaning only',
  keyword: 'Keyword only',
  experiment_1_no_rag: '1: Without memory',
  experiment_2_with_rag: '2: With memory',
  ta: 'Tamil',
  en: 'English',
  'ta-en': 'Mixed',
};

const nameOf = (key: string) => NAMES[key] ?? key.replaceAll('_', ' ');
const NOT_MEASURED: Cell = { text: 'Not measured', share: null };

function percent(value: number | null): Cell {
  return value === null ? NOT_MEASURED : { text: `${Math.round(value * 100)}%`, share: value };
}

function seconds(value: number | null): Cell {
  return value === null ? NOT_MEASURED : { text: `${value.toFixed(1)} s`, share: null };
}

function personaNote(report: Report): string[] {
  return report.persona_id
    ? []
    : ['This file does not say whose memories were tested. It may be a run on sample data.'];
}

export function retrievalTable(report: RetrievalReport): ScoreTable {
  const { modes } = report;
  return {
    facts: [
      `${report.answerable_questions} questions with an answer`,
      `${report.unanswerable_questions} without`,
      ...(report.indexed_points === null
        ? []
        : [`${report.indexed_points.toLocaleString('en')} indexed passages`]),
    ],
    notes: personaNote(report),
    columns: modes.map((m) => nameOf(m.mode)),
    rows: [
      {
        label: 'Right memory in the top 5',
        hint: 'Recall@5',
        cells: modes.map((m) => percent(m.recall_at_5)),
      },
      {
        label: 'How near the top it was',
        hint: 'MRR, where 1.00 means always first',
        cells: modes.map((m) =>
          m.mrr === null ? NOT_MEASURED : { text: m.mrr.toFixed(2), share: m.mrr },
        ),
      },
      {
        label: 'Returned nothing when there was no answer',
        hint: 'Abstention rate',
        cells: modes.map((m) => percent(m.abstention_rate)),
      },
    ],
  };
}

export function chatTable(report: ChatReport): ScoreTable {
  const { experiments } = report;
  return {
    facts: [
      report.model ?? 'Unknown model',
      `${report.answerable_questions} questions with an answer`,
      `${report.unanswerable_questions} without`,
      `${report.identity_questions} asking who it is`,
    ],
    notes: [
      ...personaNote(report),
      ...(report.provider === 'local_fallback'
        ? ['Answers came from the built-in stand-in, not from a language model.']
        : []),
    ],
    columns: experiments.map((e) => nameOf(e.experiment)),
    rows: [
      {
        label: 'Answers based on a memory',
        hint: 'Grounded rate',
        cells: experiments.map((e) => percent(e.grounded_rate)),
      },
      {
        label: 'Used the expected memory',
        hint: 'Source hit rate',
        cells: experiments.map((e) => percent(e.expected_source_hit_rate)),
      },
      {
        label: 'Said “not found” when there was no answer',
        hint: 'Abstention accuracy',
        cells: experiments.map((e) => percent(e.abstention_accuracy)),
      },
      {
        label: 'Said it is an AI when asked',
        hint: 'Identity disclosure',
        cells: experiments.map((e) => percent(e.identity_disclosure_rate)),
      },
      {
        label: 'Flagged for claiming an unsupported memory',
        hint: 'Caught by the automatic reply check; lower is better',
        cells: experiments.map((e) => percent(e.ungrounded_claim_rate)),
      },
      {
        label: 'Average time to answer',
        hint: 'Lower is better',
        cells: experiments.map((e) =>
          seconds(e.avg_latency_ms === null ? null : e.avg_latency_ms / 1000),
        ),
      },
    ],
  };
}

export function voiceTable(report: VoiceReport): ScoreTable {
  const { languages } = report;
  const rated = Object.entries(report.ratings).filter(([, score]) => score !== null);
  return {
    facts: [
      `${report.passed_sentences} of ${report.total_sentences} sentences produced usable audio`,
      ...rated.map(([dimension, score]) => `${nameOf(dimension)}: ${score}`),
    ],
    notes: [
      ...(report.backends.includes('local_fallback')
        ? ['These are test tones, not the cloned voice.']
        : []),
      ...(report.synthetic ? ['The reference clips were made up for the test.'] : []),
      ...(rated.length ? [] : ['Nobody has rated how much it sounds like the real voice yet.']),
    ],
    columns: languages.map((l) => nameOf(l.language)),
    rows: [
      {
        label: 'Produced usable audio',
        hint: 'Checks the file, not the likeness',
        cells: languages.map((l) =>
          l.total ? { text: `${l.passed} of ${l.total}`, share: l.passed / l.total } : NOT_MEASURED,
        ),
      },
      {
        label: 'Average time per sentence',
        hint: 'Lower is better',
        cells: languages.map((l) => seconds(l.avg_latency_sec)),
      },
    ],
  };
}
