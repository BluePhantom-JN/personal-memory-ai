import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { ComponentFixture, TestBed } from '@angular/core/testing';

import { Conversation } from '../core/conversation';
import { Chat } from './chat';

const SOURCE = {
  conversation_id: 'conv_1',
  segment_id: 'seg_1',
  segment_ids: ['seg_1'],
  start_time: 65,
  end_time: 70,
  date: '2024-07-01',
  time: null,
  speaker: 'mother',
  snippet: 'நல்லா prepare பண்ணு',
  memory_type: 'verified',
  source_verified: true,
};

const REPLY = {
  chat_id: 'chat_1',
  session_id: 'sess_1',
  reply: 'Prepare well [conv_1 | seg_1].',
  detected_language: 'en',
  abstained: false,
  sources: [SOURCE],
};

const VOICE_REPLY = {
  transcript: 'Hello amma',
  detected_language: 'en',
  asr_backend: 'faster_whisper',
  ai_text: 'A reply',
  sources: [],
  responder_mode: 'phase3_rag_llm',
  synthesized_audio_url: '/api/v1/voice/audio/a1',
  tts_backend: 'colab_http',
};

describe('Chat', () => {
  let fixture: ComponentFixture<Chat>;
  let http: HttpTestingController;
  let page: HTMLElement;

  const create = async () => {
    TestBed.configureTestingModule({
      imports: [Chat],
      providers: [provideHttpClient(), provideHttpClientTesting()],
    });
    http = TestBed.inject(HttpTestingController);
    fixture = TestBed.createComponent(Chat);
    page = fixture.nativeElement;
    await fixture.whenStable();
    http.expectOne('/api/v1/health').flush({ status: 'ok', services: {} });
  };

  const type = async (text: string) => {
    const box = page.querySelector('textarea')!;
    box.value = text;
    box.dispatchEvent(new Event('input'));
    await fixture.whenStable();
    return box;
  };

  const button = (label: string) =>
    [...page.querySelectorAll('button')].find((b) => b.textContent!.trim() === label)!;

  const send = async (text: string) => {
    await type(text);
    button('Send').click();
    await fixture.whenStable();
    return http.expectOne('/api/v1/chat');
  };

  beforeEach(async () => {
    sessionStorage.clear();
    vi.spyOn(HTMLMediaElement.prototype, 'pause').mockImplementation(() => undefined);
    vi.spyOn(HTMLMediaElement.prototype, 'play').mockResolvedValue(undefined);
    await create();
  });

  afterEach(() => {
    http.verify();
    vi.restoreAllMocks();
  });

  it('shows a labelled reply and opens the cited source', async () => {
    (await send('What did she say?')).flush(REPLY);
    await fixture.whenStable();

    expect(page.querySelector('.reply .badge')!.textContent).toBe('AI-generated');
    expect(page.querySelector('.words')!.textContent).toBe('Prepare well1.');

    page.querySelector<HTMLButtonElement>('.cite')!.click();
    await fixture.whenStable();
    const panel = page.querySelector('app-source-panel')!;
    expect(panel.textContent).toContain('நல்லா prepare பண்ணு');
    expect(panel.textContent).toContain('2024-07-01, 1:05–1:10 in the recording');
    expect(panel.querySelector('li.selected')).toBeTruthy();
    http
      .expectOne('/api/v1/conversations/conv_1')
      .flush({ detail: 'x' }, { status: 503, statusText: 'x' });
    await fixture.whenStable();
    expect(panel.textContent).toContain('நல்லா prepare பண்ணு'); // the snippet stays
  });

  it('shows every turn a source covers, not only its first', async () => {
    const source = { ...SOURCE, segment_ids: ['seg_1', 'seg_2'] };
    (await send('Hi')).flush({ ...REPLY, sources: [source] });
    await fixture.whenStable();
    button('View 1 source').click();
    await fixture.whenStable();
    http.expectOne('/api/v1/conversations/conv_1').flush({
      turns: [
        { segment_id: 'seg_1', speaker: 'son', text_original: 'Question' },
        { segment_id: 'seg_2', speaker: 'mother', text_original: 'Answer' },
        { segment_id: 'seg_3', speaker: 'son', text_original: 'Unrelated' },
      ],
    });
    await fixture.whenStable();
    const turns = [...page.querySelectorAll('.turn')].map((t) => t.textContent);
    expect(turns).toEqual(['SonQuestion', 'MotherAnswer']);
  });

  it('marks a source that nobody verified', async () => {
    (await send('Hi')).flush({ ...REPLY, sources: [{ ...SOURCE, source_verified: false }] });
    await fixture.whenStable();
    button('View 1 source').click();
    await fixture.whenStable();
    http.expectOne('/api/v1/conversations/conv_1').flush({ turns: [] });
    expect(page.querySelector('.check')!.textContent).toBe('Not verified');
  });

  it('continues the same backend session', async () => {
    const first = await send('One');
    expect(first.request.body.session_id).toBeNull();
    first.flush(REPLY);
    const second = await send('Two');
    expect(second.request.body.session_id).toBe('sess_1');
    second.flush(REPLY);
  });

  it('says when no memory was found', async () => {
    (await send('Moon?')).flush({ ...REPLY, reply: 'Not found.', abstained: true, sources: [] });
    await fixture.whenStable();
    expect(page.querySelector('.none')!.textContent).toContain('No matching memory found');
  });

  it('shows the backend error and can try again', async () => {
    (await send('Hi')).flush({ detail: 'LLM down' }, { status: 503, statusText: 'x' });
    await fixture.whenStable();
    expect(page.querySelector('.error')!.textContent).toContain('LLM down');

    button('Try again').click();
    http.expectOne('/api/v1/chat').flush(REPLY);
    http.expectOne('/api/v1/health').flush({ status: 'ok', services: {} });
    await fixture.whenStable();
    expect(page.querySelector('.error')).toBeNull();
    expect(page.querySelectorAll('.user').length).toBe(1);
  });

  it('does not send while an input method is composing', async () => {
    const box = await type('அம்');
    box.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter', isComposing: true }));
    http.expectNone('/api/v1/chat');
    box.dispatchEvent(new KeyboardEvent('keydown', { key: 'Enter' }));
    http.expectOne('/api/v1/chat').flush(REPLY);
  });

  it('reads a reply aloud without citations and says when it is only a test tone', async () => {
    (await send('Hi')).flush(REPLY);
    await fixture.whenStable();
    button('Listen').click();
    const speech = http.expectOne('/api/v1/voice/synthesize');
    expect(speech.request.body.text).toBe('Prepare well.');
    speech.flush({ synthesized_audio_url: '/api/v1/voice/audio/a1', backend: 'local_fallback' });
    await vi.waitFor(() => expect(button('Stop')).toBeTruthy());
    expect(page.textContent).toContain('test tone');
  });

  it('ignores a late answer after starting a new conversation', async () => {
    const pending = await send('Hi');
    button('New conversation').click();
    await fixture.whenStable();
    expect(pending.cancelled).toBe(true);
    expect(page.querySelector('.empty')).toBeTruthy();
    expect(sessionStorage.length).toBe(0);
  });

  it('restores the conversation and its session after a reload', async () => {
    (await send('Hi')).flush(REPLY);
    TestBed.resetTestingModule();
    await create();
    expect(page.querySelectorAll('article').length).toBe(2);
    const next = await send('Again');
    expect(next.request.body.session_id).toBe('sess_1');
    next.flush(REPLY);
  });

  it('shows the transcript of a voice message', async () => {
    TestBed.inject(Conversation).sendVoice(new Blob(['x'], { type: 'audio/webm' }), 'auto');
    http.expectOne('/api/v1/chat/voice').flush(VOICE_REPLY);
    await fixture.whenStable();
    expect(page.querySelector('.bubble')!.textContent).toContain('Hello amma');
    expect(page.querySelector('.reply .note')).toBeNull();
  });

  it('never shows the sample transcript as the user’s words', async () => {
    TestBed.inject(Conversation).sendVoice(new Blob(['x'], { type: 'audio/webm' }), 'auto');
    http.expectOne('/api/v1/chat/voice').flush({ ...VOICE_REPLY, asr_backend: 'local_fallback' });
    await fixture.whenStable();
    expect(page.textContent).not.toContain('Hello amma');
    expect(page.querySelector('.reply')).toBeNull();
    expect(page.querySelector('.error')!.textContent).toContain('Speech recognition is not set up');
  });
});
