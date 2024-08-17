"""NegEx-style negation scope detection.

A mention is negated when a negation trigger precedes it within a 6-token window with no scope
terminator between them (or, for a few post-triggers, when one follows it). Pseudo-negations such
as "no change in" are masked first so they never act as triggers.
"""

from __future__ import annotations

import re

WINDOW = 6

PRE_TRIGGERS = [
    "no evidence of",
    "no signs of",
    "no sign of",
    "no complaints of",
    "no complaint of",
    "negative for",
    "free of",
    "absence of",
    "without any",
    "without",
    "denies any",
    "denies",
    "denied",
    "denying",
    "deny",
    "never had",
    "not",
    "no",
]
POST_TRIGGERS = [
    "was ruled out",
    "is ruled out",
    "were ruled out",
    "are ruled out",
    "has been ruled out",
    "was excluded",
    "is excluded",
    "were excluded",
    "has been excluded",
    "excluded",
    "is absent",
    "was absent",
    "unlikely",
]
PSEUDO_NEGATIONS = [
    "no significant change",
    "no change",
    "no changes",
    "no increase",
    "no decrease",
    "no improvement",
    "no worsening",
    "not only",
    "not necessarily",
    "not certain",
    "gram negative",
    "without difficulty",
    "no longer",
]
TERMINATORS = {
    "but",
    "however",
    "although",
    "though",
    "except",
    "yet",
    "aside",
    "apart",
    # affirmative verbs end a negation scope too: "no fever, reports cough"
    "reports",
    "reported",
    "endorses",
    "endorsed",
    "complains",
    "complained",
}
_TERMINATOR_PUNCT = {".", ";", ":"}

_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:[-'/][A-Za-z0-9]+)*|[.,;:()]")


class _Token:
    __slots__ = ("end", "start", "text")

    def __init__(self, text: str, start: int, end: int) -> None:
        self.text = text
        self.start = start
        self.end = end


def _tokenize(text: str) -> list[_Token]:
    return [_Token(m.group(0).lower(), m.start(), m.end()) for m in _TOKEN_RE.finditer(text)]


def _phrase_matches(tokens: list[_Token], i: int, phrase: list[str]) -> bool:
    return [t.text for t in tokens[i : i + len(phrase)]] == phrase


def _find_phrases(tokens: list[_Token], phrases: list[str]) -> list[tuple[int, int]]:
    """(first, last) token indices of every phrase occurrence; longest phrase wins at a start."""
    split = sorted((p.split() for p in phrases), key=len, reverse=True)
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(tokens):
        for phrase in split:
            if _phrase_matches(tokens, i, phrase):
                spans.append((i, i + len(phrase) - 1))
                i += len(phrase) - 1
                break
        i += 1
    return spans


def _word_distance(tokens: list[_Token], a: int, b: int) -> int:
    """Number of word tokens (punctuation excluded) from index a up to index b."""
    return sum(1 for t in tokens[a + 1 : b + 1] if t.text not in {",", "(", ")", ".", ";", ":"})


def _blocked(tokens: list[_Token], a: int, b: int) -> bool:
    """True when a terminator sits strictly between token indices a and b."""
    return any(t.text in TERMINATORS or t.text in _TERMINATOR_PUNCT for t in tokens[a + 1 : b])


def has_negation_trigger(text: str) -> bool:
    tokens = _tokenize(text)
    masked = {i for a, b in _find_phrases(tokens, PSEUDO_NEGATIONS) for i in range(a, b + 1)}
    return any(a not in masked for a, _ in _find_phrases(tokens, PRE_TRIGGERS))


def negated_mentions(text: str, spans: list[tuple[int, int]]) -> list[bool]:
    """For each (start, end) character span, whether the mention at that span is negated."""
    tokens = _tokenize(text)
    masked = {i for a, b in _find_phrases(tokens, PSEUDO_NEGATIONS) for i in range(a, b + 1)}
    pre = [(a, b) for a, b in _find_phrases(tokens, PRE_TRIGGERS) if a not in masked]
    post = _find_phrases(tokens, POST_TRIGGERS)
    result: list[bool] = []
    for start, end in spans:
        first = next((i for i, t in enumerate(tokens) if t.end > start), len(tokens))
        last = max(first, max((i for i, t in enumerate(tokens) if t.start < end), default=first))
        negated = any(
            b < first
            and _word_distance(tokens, b, first) <= WINDOW
            and not _blocked(tokens, b, first)
            for _, b in pre
        )
        if not negated:
            negated = any(
                a > last
                and _word_distance(tokens, last, a) <= WINDOW
                and not _blocked(tokens, last, a)
                for a, _ in post
            )
        result.append(negated)
    return result
