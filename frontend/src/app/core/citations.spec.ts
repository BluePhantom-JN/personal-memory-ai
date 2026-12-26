import { ChatSource } from './chat-api';
import { parseReply, spokenText } from './citations';

const source = (conversation_id: string, segment_id: string, segment_ids: string[] = []) =>
  ({ conversation_id, segment_id, segment_ids }) as ChatSource;

const sources = [
  source('conv_1', 'seg_1', ['seg_1', 'seg_2']),
  source('conv_1', 'seg_2', ['seg_2', 'seg_3']),
  source('wa_7', 'wa_7_msg_1'),
];

describe('parseReply', () => {
  it('turns a citation into a numbered source and drops its ID', () => {
    expect(parseReply('She said yes [conv_1 | seg_1 | 6:01 pm].', sources)).toEqual([
      { text: 'She said yes' },
      { source: 0 },
      { text: '.' },
    ]);
  });

  it('prefers the main turn over an overlapping window', () => {
    expect(parseReply('[conv_1 | seg_2]', sources)).toEqual([{ source: 1 }]);
    expect(parseReply('[conv_1 | seg_3]', sources)).toEqual([{ source: 1 }]);
  });

  it('handles several citations in one bracket and labelled IDs', () => {
    const reply = '[conversation_id: conv_1 | segment_id: seg_1, wa_7 | wa_7_msg_1]';
    expect(parseReply(reply, sources)).toEqual([{ source: 0 }, { source: 2 }]);
  });

  it('does not match a segment ID that belongs to another conversation', () => {
    const twins = [source('conv_1', 'seg_1'), source('conv_2', 'seg_1')];
    expect(parseReply('[conv_2 | seg_1]', twins)).toEqual([{ source: 1 }]);
  });

  it('falls back to the conversation when only that is cited', () => {
    expect(parseReply('Yes [wa_7]', sources)).toEqual([{ text: 'Yes' }, { source: 2 }]);
  });

  it('keeps ordinary brackets and removes unmatched citations', () => {
    expect(parseReply('She [laughing] agreed [conv_9 | seg_9]', sources)).toEqual([
      { text: 'She [laughing] agreed' },
    ]);
  });

  it('leaves citations out of the spoken text', () => {
    const parts = parseReply('அம்மா வர சொன்னாங்க [conv_1 | seg_1]. சரி.', sources);
    expect(spokenText(parts)).toBe('அம்மா வர சொன்னாங்க. சரி.');
  });
});
