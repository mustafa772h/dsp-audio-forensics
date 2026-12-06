"""Conservative NATO phonetic alphabet and spoken-digit interpretation."""

from __future__ import annotations

import re
from dataclasses import dataclass

NATO_WORDS = {
    "alfa": "A", "alpha": "A", "bravo": "B", "charlie": "C", "delta": "D",
    "echo": "E", "foxtrot": "F", "golf": "G", "hotel": "H", "india": "I",
    "juliett": "J", "juliet": "J", "kilo": "K", "lima": "L", "mike": "M",
    "november": "N", "oscar": "O", "papa": "P", "quebec": "Q", "romeo": "R",
    "sierra": "S", "tango": "T", "uniform": "U", "victor": "V", "whiskey": "W",
    "xray": "X", "x-ray": "X", "yankee": "Y", "zulu": "Z",
}
DIGIT_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
    "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9",
}
TOKEN_RE = re.compile(r"[A-Za-z]+(?:-[A-Za-z]+)?|[0-9]")


@dataclass(frozen=True)
class PhoneticToken:
    spoken: str
    interpreted: str | None


@dataclass(frozen=True)
class PhoneticInterpretation:
    tokens: tuple[PhoneticToken, ...]
    candidate_sequence: str
    recognized_count: int
    unknown_count: int


def interpret_phonetic_transcript(text: str) -> PhoneticInterpretation:
    """Interpret only explicit NATO words and digits; mark every unknown token."""
    raw_tokens = TOKEN_RE.findall(str(text))
    converted: list[PhoneticToken] = []
    sequence: list[str] = []
    recognized = 0
    for raw in raw_tokens:
        key = raw.lower()
        value = NATO_WORDS.get(key) or DIGIT_WORDS.get(key)
        if value is None and len(raw) == 1 and raw.isdigit():
            value = raw
        converted.append(PhoneticToken(spoken=raw, interpreted=value))
        if value is None:
            sequence.append(f"[?{raw}?]")
        else:
            recognized += 1
            sequence.append(value)
    return PhoneticInterpretation(
        tokens=tuple(converted),
        candidate_sequence="".join(sequence),
        recognized_count=recognized,
        unknown_count=len(converted) - recognized,
    )
