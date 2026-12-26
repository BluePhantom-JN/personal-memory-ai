import { ChatSource } from './chat-api';

/** Plain text, or the index of the source a citation points at. */
export type ReplyPart = { text: string } | { source: number };

// Same record IDs as `_ENTITY_ID` in backend/app/intelligence/response_validator.py
const ENTITY_ID = /\b(?:batch_)?(?:conv|wa|mem|seg)[_-][A-Za-z0-9_-]+/i;
const BRACKETED = /\s*\[([^[\]]*)\]/g;
const ID_LABEL = /^(?:conversation|segment)(?:_id)?\s*[:=]\s*/i;

function citedSources(inner: string, sources: ChatSource[]): number[] {
  const tokens = inner
    .split(/[|,;]/)
    .map((token) => token.trim().replace(ID_LABEL, '').toLowerCase())
    .filter(Boolean);
  const conversations = sources.map((s) => s.conversation_id.toLowerCase());
  const named = new Set(tokens.filter((token) => conversations.includes(token)));
  const inScope = (i: number) => named.size === 0 || named.has(conversations[i]);

  const found = new Set<number>();
  for (const token of tokens) {
    if (named.has(token)) {
      continue;
    }
    // Windows overlap, so prefer the source whose main turn is the cited one.
    let index = sources.findIndex((s, i) => inScope(i) && s.segment_id.toLowerCase() === token);
    if (index < 0) {
      index = sources.findIndex(
        (s, i) => inScope(i) && s.segment_ids.some((id) => id.toLowerCase() === token),
      );
    }
    if (index >= 0) {
      found.add(index);
    }
  }
  if (found.size === 0) {
    for (const name of named) {
      found.add(conversations.indexOf(name));
    }
  }
  return [...found];
}

/** Replace `[conversation | segment | time]` citations with links to numbered sources. */
export function parseReply(reply: string, sources: ChatSource[]): ReplyPart[] {
  const parts: ReplyPart[] = [];
  const addText = (text: string) => {
    const last = parts.at(-1);
    if (!text) {
      return;
    }
    if (last && 'text' in last) {
      last.text += text;
    } else {
      parts.push({ text });
    }
  };

  let end = 0;
  for (const match of reply.matchAll(BRACKETED)) {
    addText(reply.slice(end, match.index));
    end = match.index + match[0].length;
    const inner = match[1];
    const cited = citedSources(inner, sources);
    if (cited.length === 0 && !inner.includes('|') && !ENTITY_ID.test(inner)) {
      addText(match[0]); // ordinary brackets, not a citation
      continue;
    }
    cited.forEach((source) => parts.push({ source }));
  }
  addText(reply.slice(end));
  return parts;
}

/** The reply without citations, for reading aloud. */
export function spokenText(parts: ReplyPart[]): string {
  return parts
    .map((part) => ('text' in part ? part.text : ''))
    .join('')
    .trim();
}
