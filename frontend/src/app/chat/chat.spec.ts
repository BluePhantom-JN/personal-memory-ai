import { provideHttpClient } from '@angular/common/http';
import { HttpTestingController, provideHttpClientTesting } from '@angular/common/http/testing';
import { ComponentFixture, TestBed } from '@angular/core/testing';

import { audioUrlWithPersona } from '../core/chat-api';
import { Conversation } from '../core/conversation';
import { VoiceRecorder } from '../core/voice-recorder';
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

const persona = (id: string, name: string) => ({
  persona_id: id,
  display_name: name,
  subtitle: `${name} subtitle`,
  primary_speaker: id,
  example_prompts: [{ language: 'en', text: `Example for ${name}` }],
  is_default: id === 'mother',
  has_reference_voice: false,
});

const PERSONAS = [persona('mother', 'Amma'), persona('sister', 'Sister')];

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
    http.expectOne('/api/v1/personas').flush(PERSONAS);
    await fixture.whenStable();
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

  it('shows a reply without an AI-generated label and opens the cited source', async () => {
    (await send('What did she say?')).flush(REPLY);
    await fixture.whenStable();

    expect(page.querySelector('.reply')!.textContent).not.toContain('AI-generated');
    expect(page.querySelector('.words')!.textContent).toBe('Prepare well1.');

    page.querySelector<HTMLButtonElement>('.cite')!.click();
    await fixture.whenStable();
    const panel = page.querySelector('app-source-panel')!;
    expect(panel.textContent).toContain('நல்லா prepare பண்ணு');
    expect(panel.textContent).toContain('2024-07-01, 1:05–1:10 in the recording');
    expect(panel.querySelector('li.selected')).toBeTruthy();
    http
      .expectOne('/api/v1/conversations/conv_1?persona_id=mother')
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
    http.expectOne('/api/v1/conversations/conv_1?persona_id=mother').flush({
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
    http.expectOne('/api/v1/conversations/conv_1?persona_id=mother').flush({ turns: [] });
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

  const switchTo = async (name: string) => {
    [...page.querySelectorAll<HTMLButtonElement>('.contact')]
      .find((c) => c.querySelector('.name')!.textContent === name)!
      .click();
    await fixture.whenStable();
  };
  const openContact = () => page.querySelector('.contact[aria-pressed=true] .name')!.textContent;
  const log = () => page.querySelector('.log')!.textContent;

  it('keeps a separate thread and session for each persona', async () => {
    (await send('Hi Amma')).flush(REPLY);
    await fixture.whenStable();

    await switchTo('Sister');
    expect(openContact()).toBe('Sister');
    expect(page.querySelector('.subtitle')!.textContent).toBe('Sister subtitle');
    expect(button('Example for Sister')).toBeTruthy();
    expect(log()).not.toContain('Hi Amma');

    const first = await send('Hi Sister');
    expect(first.request.body.persona_id).toBe('sister');
    expect(first.request.body.session_id).toBeNull();
    first.flush({ ...REPLY, session_id: 'sess_2' });
    await fixture.whenStable();

    await switchTo('Amma');
    expect(log()).toContain('Hi Amma');
    expect(log()).not.toContain('Hi Sister');
    const next = await send('Again');
    expect(next.request.body.persona_id).toBe('mother');
    expect(next.request.body.session_id).toBe('sess_1');
    next.flush(REPLY);
  });

  it('puts a late answer in the thread that asked', async () => {
    const pending = await send('Slow question');
    await switchTo('Sister');
    expect(page.querySelector('.waiting')).toBeNull();
    pending.flush(REPLY);
    await fixture.whenStable();
    expect(page.querySelector('.reply')).toBeNull();
    await switchTo('Amma');
    expect(page.querySelectorAll('.reply').length).toBe(1);
  });

  it('stops audio and recording and closes the sources on a switch', async () => {
    (await send('Hi')).flush(REPLY);
    await fixture.whenStable();
    button('Listen').click();
    http
      .expectOne('/api/v1/voice/synthesize')
      .flush({ synthesized_audio_url: '/api/v1/voice/audio/a1', backend: 'colab_http' });
    await vi.waitFor(() => expect(button('Stop')).toBeTruthy());
    button('View 1 source').click();
    await fixture.whenStable();
    http.expectOne('/api/v1/conversations/conv_1?persona_id=mother').flush({ turns: [] });
    const cancel = vi.spyOn(TestBed.inject(VoiceRecorder), 'cancel');
    const pause = vi.mocked(HTMLMediaElement.prototype.pause);
    pause.mockClear();

    await switchTo('Sister');
    expect(pause).toHaveBeenCalled();
    expect(cancel).toHaveBeenCalled();
    expect(page.querySelector('app-source-panel')).toBeNull();
    await switchTo('Amma');
    expect(button('Stop')).toBeUndefined();
  });

  it('drops a recording whose microphone opened after a switch', async () => {
    const recorder = TestBed.inject(VoiceRecorder);
    let opened = () => {};
    vi.spyOn(recorder, 'start').mockReturnValue(new Promise((resolve) => (opened = resolve)));
    button('Speak').click();
    await switchTo('Sister');
    const cancel = vi.spyOn(recorder, 'cancel');
    opened();
    await vi.waitFor(() => expect(cancel).toHaveBeenCalled());
  });

  it('asks for the voice and the recorded turns of the open persona', async () => {
    await switchTo('Sister');
    (await send('Hi')).flush({ ...REPLY, sources: [{ ...SOURCE, speaker: 'sister' }] });
    await fixture.whenStable();
    button('View 1 source').click();
    await fixture.whenStable();
    http.expectOne('/api/v1/conversations/conv_1?persona_id=sister').flush({ turns: [] });
    expect(page.querySelector('.turn .primary')!.textContent).toBe('Sister');

    button('Listen').click();
    const speech = http.expectOne('/api/v1/voice/synthesize');
    expect(speech.request.body.persona_id).toBe('sister');
    speech.flush({ synthesized_audio_url: '/api/v1/voice/audio/a1', backend: 'colab_http' });
    await vi.waitFor(() => expect(button('Stop')).toBeTruthy());

    TestBed.inject(Conversation).sendVoice(new Blob(['x'], { type: 'audio/webm' }), 'auto');
    const voice = http.expectOne('/api/v1/chat/voice');
    expect((voice.request.body as FormData).get('persona_id')).toBe('sister');
    voice.flush(VOICE_REPLY);
  });

  it('clears only the open persona and restores the rest after a reload', async () => {
    (await send('Hi Amma')).flush(REPLY);
    await switchTo('Sister');
    (await send('Hi Sister')).flush(REPLY);
    await fixture.whenStable();
    button('New conversation').click();
    TestBed.resetTestingModule();
    await create();
    expect(openContact()).toBe('Sister');
    expect(page.querySelector('.empty')).toBeTruthy();
    await switchTo('Amma');
    expect(log()).toContain('Hi Amma');
  });

  it('shows the latest message and unread replies of each contact', async () => {
    const amma = () => page.querySelector('.contact')!;
    expect(amma().textContent).toContain('No messages yet');
    const pending = await send('Slow question');
    expect(amma().querySelector('.preview')!.textContent).toBe('typing…');
    await switchTo('Sister');
    pending.flush(REPLY);
    await fixture.whenStable();
    expect(amma().querySelector('.preview')!.textContent).toBe('Prepare well.');
    expect(amma().querySelector('.unread')!.textContent).toBe('1 unread');
    await switchTo('Amma');
    expect(amma().querySelector('.unread')).toBeNull();
  });

  it('shows the time of each message and one date for the day', async () => {
    (await send('Hi')).flush(REPLY);
    await fixture.whenStable();
    expect(page.querySelectorAll('.bubble time').length).toBe(2);
    expect([...page.querySelectorAll('.day')].map((d) => d.textContent)).toEqual(['Today']);
  });

  it('offers the microphone until something is typed', async () => {
    expect(button('Speak')).toBeTruthy();
    expect(button('Send')).toBeUndefined();
    await type('Hi');
    expect(button('Speak')).toBeUndefined();
    expect(button('Send')).toBeTruthy();
  });
});

describe('audioUrlWithPersona', () => {
  it('sets the persona once', () => {
    expect(audioUrlWithPersona('/a/1', 'mother')).toBe('/a/1?persona_id=mother');
    expect(audioUrlWithPersona('/a/1?persona_id=sister', 'sister')).toBe('/a/1?persona_id=sister');
  });
});
