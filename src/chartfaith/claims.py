"""Split a summary into atomic claims, keeping character spans into the original text."""

from __future__ import annotations

import re
from dataclasses import dataclass

from chartfaith.negation import has_negation_trigger
from chartfaith.slots import extract_slots

_ABBREVIATIONS = {"dr", "mr", "mrs", "ms", "vs", "pt", "approx", "inj", "tab", "fig", "st", "dept"}
_BOUNDARY_RE = re.compile(r"[.!?]+(?=\s|$)|\n+")
_CLAUSE_RE = re.compile(r"\s*;\s*|,?\s+and\s+")


@dataclass(frozen=True)
class Claim:
    id: str
    text: str
    start: int
    end: int
    sentence: int  # index of the sentence the claim came from


def split_sentences(text: str) -> list[tuple[int, int]]:
    """Character spans (start, end) of sentences, whitespace trimmed, terminator included."""
    spans: list[tuple[int, int]] = []
    start = 0

    def emit(end: int) -> None:
        s, e = start, end
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append((s, e))

    for m in _BOUNDARY_RE.finditer(text):
        if text[m.start()] != "\n":
            word = re.search(r"([A-Za-z]+)\.$", text[: m.end()])
            if m.group(0) == "." and word and word.group(1).lower() in _ABBREVIATIONS:
                continue
            rest = text[m.end() :].lstrip(" \t")
            if rest and rest[0].islower():
                continue
        emit(m.end())
        start = m.end()
    emit(len(text))
    return spans


def split_claims(text: str) -> list[Claim]:
    """Sentences, then coordinated clauses ("; " and " and ") whose two sides each carry an entity.

    A split at " and " is skipped when the left side holds a negation trigger and the right side
    none, because the right side would inherit the negation ("denied chest pain and cough").
    """
    claims: list[Claim] = []
    for index, (s_start, s_end) in enumerate(split_sentences(text)):
        seg_start = s_start
        for m in _CLAUSE_RE.finditer(text, s_start, s_end):
            left = text[seg_start : m.start()]
            right = text[m.end() : s_end]
            if not (extract_slots(left).has_entity and extract_slots(right).has_entity):
                continue
            if m.group(0).strip(", ") == "and" and (
                has_negation_trigger(left) and not has_negation_trigger(right)
            ):
                continue
            claims.append(_make(claims, text, seg_start, m.start(), index))
            seg_start = m.end()
        claims.append(_make(claims, text, seg_start, s_end, index))
    return claims


def _make(claims: list[Claim], text: str, start: int, end: int, sentence: int) -> Claim:
    return Claim(f"c{len(claims) + 1:02d}", text[start:end], start, end, sentence)
