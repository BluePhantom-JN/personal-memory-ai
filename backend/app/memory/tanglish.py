"""Convert Tanglish (Tamil typed in Latin letters) to Tamil script for searching.

Spelling in Tanglish is free-form, so letters are not converted one by one. Each typed word is
reduced to a rough sound key and matched to the Tamil words that really occur in the transcripts.
Everything runs locally and needs no model.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import re
from typing import Iterable

_CONSONANTS = {
    "க": "k", "ங": "n", "ச": "s", "ஜ": "s", "ஞ": "n", "ட": "t", "ண": "n", "த": "t",
    "ந": "n", "ப": "p", "ம": "m", "ய": "y", "ர": "r", "ல": "l", "வ": "v", "ழ": "l",
    "ள": "l", "ற": "r", "ன": "n", "ஷ": "s", "ஸ": "s", "ஹ": "h", "ஶ": "s",
}
_VOWELS = {
    "அ": "a", "ஆ": "a", "இ": "i", "ஈ": "i", "உ": "u", "ஊ": "u", "எ": "e", "ஏ": "e",
    "ஐ": "ai", "ஒ": "o", "ஓ": "o", "ஔ": "au",
}
_VOWEL_SIGNS = {
    "ா": "a", "ி": "i", "ீ": "i", "ு": "u", "ூ": "u", "ெ": "e", "ே": "e",
    "ை": "ai", "ொ": "o", "ோ": "o", "ௌ": "au",
}
_PULLI = "்"

# Longest spellings first
_LATIN_RULES = (
    ("ndr", "nr"), ("tch", "s"), ("zh", "l"), ("sh", "s"), ("ch", "s"), ("th", "t"),
    ("dh", "t"), ("bh", "p"), ("ph", "p"), ("gh", "k"), ("kh", "k"), ("ck", "k"),
    ("ee", "i"), ("ea", "i"), ("oo", "u"), ("ae", "e"), ("ei", "e"), ("ce", "se"),
    ("ci", "si"), ("j", "s"), ("c", "k"),
    ("z", "s"), ("d", "t"), ("b", "p"), ("g", "k"), ("q", "k"), ("f", "p"), ("w", "v"),
    ("x", "ks"),
)

# Below this share, Latin-only turns are strays and searching for them adds noise
_MIN_LATIN_SHARE = 0.01

_TAMIL_WORD_RE = re.compile(r"[\u0B80-\u0BFF]+")
_TOKEN_RE = re.compile(r"[A-Za-z]+|[^A-Za-z]+")
_LATIN_WORD_RE = re.compile(r"[A-Za-z]+")
_REPEAT_RE = re.compile(r"(.)\1+")
_VOWEL_RE = re.compile(r"[aeiou]")

# Words that mark a sentence as English. None is a common Tanglish spelling.
_ENGLISH_WORDS = frozenset(
    "the is are was were am be been do does did has have had what when where who why how which "
    "i you he she it we they my your his her our their me him them us this that these those and "
    "or but if of to in at on for from with about after before not can could will would should "
    "a new said say says tell told talk talked going went being there because an".split()
)


def _latin_key(word: str) -> str:
    key = word.lower()
    for spelling, sound in _LATIN_RULES:
        key = key.replace(spelling, sound)
    return _REPEAT_RE.sub(r"\1", key)


def _tamil_key(word: str) -> str:
    # ற்ற is spoken and typed as "tth": பற்றி -> pathi
    text = word.replace("ற்ற", "த்த")
    out: list[str] = []
    for i, ch in enumerate(text):
        if ch in _CONSONANTS:
            out.append(_CONSONANTS[ch])
            following = text[i + 1] if i + 1 < len(text) else ""
            if following != _PULLI and following not in _VOWEL_SIGNS:
                out.append("a")
        else:
            out.append(_VOWEL_SIGNS.get(ch) or _VOWELS.get(ch) or "")
    return _REPEAT_RE.sub(r"\1", "".join(out))


def _latin_detail(word: str) -> str:
    """Spelling hints the sound key drops: long vowels, and "th" as a dental sound."""
    text = word.lower().replace("th", "T").replace("dh", "T")
    text = text.replace("ee", "I").replace("oo", "U").replace("aa", "A")
    return re.sub(r"[^aeiouAIUTtd]", "", text).replace("d", "t")


def _tamil_detail(word: str) -> str:
    text = word.replace("ற்ற", "த்த").replace("த்த", "த").replace("ட்ட", "ட")
    long_vowels = {"ஆ": "A", "ா": "A", "ஈ": "I", "ீ": "I", "ஊ": "U", "ூ": "U"}
    out: list[str] = []
    for i, ch in enumerate(text):
        if ch in _CONSONANTS:
            out.append({"த": "T", "ட": "t"}.get(ch, ""))
            following = text[i + 1] if i + 1 < len(text) else ""
            if following != _PULLI and following not in _VOWEL_SIGNS:
                out.append("a")
        else:
            out.append(long_vowels.get(ch) or _VOWEL_SIGNS.get(ch) or _VOWELS.get(ch) or "")
    return "".join(out)


def _skeleton(key: str) -> str:
    """Consonants only; a leading vowel is kept as a marker so short words stay apart."""
    marker = "_" if key[:1] in "aeiou" else ""
    return marker + _REPEAT_RE.sub(r"\1", _VOWEL_RE.sub("", key))


def _distance(a: str, b: str) -> int:
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        previous, row[0] = row[0], i
        for j, cb in enumerate(b, start=1):
            previous, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, previous + (ca != cb))
    return row[-1]


def is_tanglish(text: str) -> bool:
    """True for Latin-letter text that does not read as an English sentence."""
    words = [w.lower() for w in _LATIN_WORD_RE.findall(text)]
    if not words:
        return False
    return sum(w in _ENGLISH_WORDS for w in words) / len(words) < 0.15


class TanglishConverter:
    """Maps Tanglish words to the closest-sounding Tamil words of one transcript collection."""

    def __init__(self, texts: Iterable[str]) -> None:
        counts: Counter[str] = Counter()
        total = latin_only = 0
        for text in texts:
            words = _TAMIL_WORD_RE.findall(text)
            counts.update(words)
            total += 1
            latin_only += not words and bool(_LATIN_WORD_RE.search(text))
        # Typed chats hold Tanglish themselves, which only the unconverted query can match
        self.has_latin_turns = total > 0 and latin_only / total >= _MIN_LATIN_SHARE
        self._by_skeleton: dict[str, list[tuple[str, str, int]]] = defaultdict(list)
        for word, count in counts.items():
            key = _tamil_key(word)
            if key:
                self._by_skeleton[_skeleton(key)].append((key, word, count))

    def convert_word(self, word: str) -> str | None:
        """Best Tamil word for one Tanglish word, or None when nothing sounds close enough."""
        match = self._closest(word)
        if match is None and len(word) > 5 and word.lower().endswith("um"):
            # "-um" (and/also) joins onto any word, so the joined form may never occur
            match = self._closest(word[:-2]) or self._closest(word[:-1])
        return match

    def _closest(self, word: str) -> str | None:
        key = _latin_key(word)
        if len(key) < 2:
            return None
        allowed = 1 if len(key) < 6 else 2
        detail = _latin_detail(word)
        best: tuple[int, int, int, str] | None = None
        for candidate_key, tamil, count in self._by_skeleton.get(_skeleton(key), ()):
            distance = _distance(key, candidate_key)
            if distance > allowed:
                continue
            rank = (distance, _distance(detail, _tamil_detail(tamil)), -count, tamil)
            if best is None or rank < best:
                best = rank
        return best[3] if best else None

    def convert(self, text: str) -> str | None:
        """Tamil-script version of a Tanglish query; None if it is not Tanglish or nothing matched.

        Words without a match stay as typed.
        """
        if not is_tanglish(text):
            return None
        changed = False
        out: list[str] = []
        for token in _TOKEN_RE.findall(text):
            tamil = self.convert_word(token) if token[0].isalpha() and token.isascii() else None
            changed = changed or tamil is not None
            out.append(tamil or token)
        return "".join(out) if changed else None
