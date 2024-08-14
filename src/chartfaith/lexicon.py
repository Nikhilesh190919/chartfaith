"""Bundled clinical lexicon and the longest-match term finder built on it."""

from __future__ import annotations

import re
from dataclasses import dataclass
from functools import cache
from importlib import resources
from typing import Any

import yaml

KINDS = ("drug", "diagnosis", "symptom", "procedure", "site", "lab", "allergen")
_SECTION_TO_KIND = {
    "drugs": "drug",
    "diagnoses": "diagnosis",
    "symptoms": "symptom",
    "procedures": "procedure",
    "sites": "site",
    "labs": "lab",
    "allergens": "allergen",
}


@dataclass(frozen=True)
class Match:
    """One lexicon term found in a text."""

    kind: str
    canonical: str
    start: int
    end: int
    text: str


class Lexicon:
    def __init__(self, data: dict[str, dict[str, Any]]) -> None:
        self.data = data
        self._ci: dict[str, tuple[str, str]] = {}
        self._cs: dict[str, tuple[str, str]] = {}
        for section, kind in _SECTION_TO_KIND.items():
            for canonical, spec in data[section].items():
                spec = spec or {}
                for term in [canonical, *spec.get("terms", [])]:
                    self._add(self._ci, term.lower(), kind, canonical)
                    if kind in ("symptom", "diagnosis") and not term.lower().endswith("s"):
                        self._add(self._ci, term.lower() + "s", kind, canonical)  # "fevers"
                for abbr in spec.get("abbr", []):
                    self._add(self._cs, abbr, kind, canonical)
        self._ci_re = self._compile(self._ci, re.IGNORECASE)
        self._cs_re = self._compile(self._cs, 0)

    @staticmethod
    def _add(table: dict[str, tuple[str, str]], surface: str, kind: str, canonical: str) -> None:
        if surface in table and table[surface] != (kind, canonical):
            raise ValueError(f"lexicon term {surface!r} is ambiguous")
        table[surface] = (kind, canonical)

    @staticmethod
    def _compile(table: dict[str, tuple[str, str]], flags: int) -> re.Pattern[str]:
        alternation = "|".join(re.escape(t) for t in sorted(table, key=len, reverse=True))
        return re.compile(rf"(?<![A-Za-z0-9])(?:{alternation})(?![A-Za-z0-9])", flags)

    def find(self, text: str) -> list[Match]:
        """Non-overlapping term matches, left to right, longest match winning on overlap."""
        found: list[Match] = []
        for pattern, table, lower in (
            (self._ci_re, self._ci, True),
            (self._cs_re, self._cs, False),
        ):
            for m in pattern.finditer(text):
                kind, canonical = table[m.group(0).lower() if lower else m.group(0)]
                found.append(Match(kind, canonical, m.start(), m.end(), m.group(0)))
        found.sort(key=lambda x: (x.start, -(x.end - x.start)))
        chosen: list[Match] = []
        for match in found:
            if chosen and match.start < chosen[-1].end:
                if match.end - match.start > chosen[-1].end - chosen[-1].start:
                    chosen[-1] = match
                continue
            chosen.append(match)
        return chosen

    def terms(self, kind: str, canonical: str) -> list[str]:
        """Every surface form (full names then abbreviations) for one canonical term."""
        section = next(s for s, k in _SECTION_TO_KIND.items() if k == kind)
        spec = self.data[section][canonical] or {}
        return [canonical, *spec.get("terms", []), *spec.get("abbr", [])]

    def section(self, kind: str) -> dict[str, dict[str, Any]]:
        name = next(s for s, k in _SECTION_TO_KIND.items() if k == kind)
        return {k: (v or {}) for k, v in self.data[name].items()}


@cache
def get_lexicon() -> Lexicon:
    raw = resources.files("chartfaith").joinpath("data/lexicon.yaml").read_text(encoding="utf-8")
    return Lexicon(yaml.safe_load(raw))
