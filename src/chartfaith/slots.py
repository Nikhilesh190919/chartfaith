"""Typed, normalized slot extraction from clinical sentences.

`extract_slots` turns one sentence or claim into medication, dose, frequency, laterality, finding
(with negation), procedure, lab, allergy and date slots. Everything the verifier compares is a
normalized value from `normalize` (dose in base units, frequency per day, ISO dates), never a
string.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal

from chartfaith.lexicon import Match, get_lexicon
from chartfaith.negation import negated_mentions
from chartfaith.normalize import (
    DOSE_RE,
    NUMBER_PATTERN,
    UNIT_PATTERN,
    Anchors,
    Dose,
    Frequency,
    RawDate,
    find_dates,
    parse_frequency,
    resolve_date,
)

# ------------------------------------------------------------------------------ mentions


@dataclass(frozen=True)
class MedMention:
    drug: str
    start: int
    end: int
    dose: Dose | None = None
    freq: Frequency | None = None


@dataclass(frozen=True)
class SiteMention:
    site: str
    laterality: str | None
    start: int
    end: int
    implied: bool = False  # True when the site comes from a procedure term such as "TKA"


@dataclass(frozen=True)
class FindingMention:
    concept: str
    category: str  # "diagnosis" or "symptom"
    negated: bool
    start: int
    end: int


@dataclass(frozen=True)
class ProcedureMention:
    procedure: str
    start: int
    end: int


@dataclass(frozen=True)
class LabMention:
    lab: str
    value: Decimal | None
    unit: str | None
    start: int
    end: int


@dataclass(frozen=True)
class AllergyMention:
    allergen: str | None  # None means "no known allergies"
    start: int
    end: int


@dataclass(frozen=True)
class DateMention:
    raw: RawDate
    event: str  # admission, discharge, procedure, followup or other

    def resolve(self, anchors: Anchors) -> date | None:
        return resolve_date(self.raw, anchors)


@dataclass
class Slots:
    text: str
    meds: list[MedMention] = field(default_factory=list)
    sites: list[SiteMention] = field(default_factory=list)
    findings: list[FindingMention] = field(default_factory=list)
    procedures: list[ProcedureMention] = field(default_factory=list)
    labs: list[LabMention] = field(default_factory=list)
    allergies: list[AllergyMention] = field(default_factory=list)
    dates: list[DateMention] = field(default_factory=list)

    def primary_keys(self) -> set[str]:
        """Entity keys a claim can be UNSUPPORTED on: what the sentence is about."""
        keys = {f"med:{m.drug}" for m in self.meds}
        keys |= {f"finding:{f.concept}" for f in self.findings}
        keys |= {f"proc:{p.procedure}" for p in self.procedures}
        keys |= {f"lab:{x.lab}" for x in self.labs}
        keys |= {f"allergy:{a.allergen or 'none'}" for a in self.allergies}
        keys |= {f"site:{s.site}" for s in self.sites if not s.implied}
        return keys

    def entity_keys(self) -> set[str]:
        """Every key a sentence can be cited for, including site and dated-event keys."""
        keys = self.primary_keys() | {f"site:{s.site}" for s in self.sites}
        keys |= {f"date:{d.event}" for d in self.dates if d.event != "other"}
        return keys

    @property
    def has_entity(self) -> bool:
        return bool(self.primary_keys())

    @property
    def has_any(self) -> bool:
        return bool(self.primary_keys() or self.dates)


# ----------------------------------------------------------------------------- patterns

_LAT_WORD = {
    "left": "left",
    "right": "right",
    "bilateral": "bilateral",
    "bilat": "bilateral",
    "b/l": "bilateral",
    "lt": "left",
    "rt": "right",
}
_GAP = r"(?:\s+(?i:lower|upper|proximal|distal|total|medial|lateral|anterior|posterior)){0,2}"
_LAT_WORD_RE = re.compile(
    rf"(?<![A-Za-z0-9])(left|right|bilateral|bilat|b/l|lt|rt)(?:[- ]sided)?\.?{_GAP}\s*$",
    re.IGNORECASE,
)
# Laterality written after the site: "knee, left", "knee on the left side", "knee (L)".
_LAT_AFTER_RE = re.compile(
    r"^\s*(?:[,:(-]\s*|\s)?(?:(?:on|in|to|of) the\s+)?"
    r"(?:(left|right|bilateral|bilat)(?:[- ]sided| side)?\b|\(?\s*([LR])\s*\))",
    re.IGNORECASE,
)
_LAT_ABBR_RE = re.compile(rf"(?<![A-Za-z0-9])\(?(L|R|Lt|Rt)\)?\.?{_GAP}\s*$")

_ALLERGY_NONE_RE = re.compile(
    r"\b(?:NKDA|NKA|no known (?:drug |medication )?allerg(?:y|ies)"
    r"|allerg(?:y|ies)\s*:\s*(?:none|nil))\b",
    re.IGNORECASE,
)
_LAB_VALUE_RE = re.compile(
    r"^\s*(?:(?:was|is|of|at|level|=|:)\s*)*(\d+(?:\.\d+)?)\s*"
    r"(%|mg/dL|g/dL|K/uL|mmol/L|mEq/L|ng/mL|pg/mL)?",
    re.IGNORECASE,
)
_DOSE_BEFORE_RE = re.compile(rf"{NUMBER_PATTERN}\s*{UNIT_PATTERN}\s*(?:of\s+)?$", re.IGNORECASE)

_EVENT_CUES = [
    ("admission", re.compile(r"\badmi(?:t|ts|tted|ssion)\b", re.IGNORECASE)),
    ("discharge", re.compile(r"\bdischarg\w*", re.IGNORECASE)),
    ("followup", re.compile(r"\bfollow[- ]?up\b|\bappointment\b|\bclinic visit\b", re.IGNORECASE)),
    (
        "procedure",
        re.compile(r"\bsurgery\b|\boperat\w*|\bunderwent\b|\bprocedure\b|\bperformed\b", re.I),
    ),
]


def normalize_unit(unit: str | None) -> str | None:
    if unit is None:
        return None
    unit = unit.lower()
    return "mmol/l" if unit == "meq/l" else unit


def laterality_before(text: str, start: int) -> str | None:
    """Laterality word or abbreviation directly in front of a site, e.g. "R knee"."""
    before = text[max(0, start - 40) : start]
    m = _LAT_WORD_RE.search(before)
    if m:
        return _LAT_WORD[m.group(1).lower()]
    m = _LAT_ABBR_RE.search(before)
    if m:
        return "left" if m.group(1) in ("L", "Lt") else "right"
    return None


def laterality_after(text: str, end: int, next_start: int | None) -> str | None:
    """Laterality right after a site; not when it belongs to the next site ("knee, left leg")."""
    m = _LAT_AFTER_RE.match(text[end : end + 30])
    if not m:
        return None
    if m.group(2):  # "(L)" / "(R)" must be upper case
        return {"L": "left", "R": "right"}.get(text[end + m.start(2) : end + m.end(2)])
    if next_start is not None and next_start - (end + m.end()) <= 12:
        return None  # another site follows closely: the side modifies that one
    return _LAT_WORD[m.group(1).lower()]


def _event_for(text: str, start: int, end: int, procedure_spans: list[tuple[int, int]]) -> str:
    cues: list[tuple[int, int, str]] = []
    for event, pattern in _EVENT_CUES:
        for m in pattern.finditer(text):
            cues.append((m.start(), m.end(), event))
    cues.extend((s, e, "procedure") for s, e in procedure_spans)
    best: tuple[int, int, str] | None = None
    for c_start, c_end, event in cues:
        if c_end <= start:
            dist, tie = start - c_end, 0
        elif c_start >= end:
            dist, tie = c_start - end, 1
        else:
            continue
        if best is None or (dist, tie) < (best[0], best[1]):
            best = (dist, tie, event)
    return best[2] if best else "other"


# --------------------------------------------------------------------------- extraction


def extract_slots(text: str) -> Slots:
    lex = get_lexicon()
    slots = Slots(text)

    none_spans = [(m.start(), m.end()) for m in _ALLERGY_NONE_RE.finditer(text)]
    for start, end in none_spans:
        slots.allergies.append(AllergyMention(None, start, end))
    matches = [m for m in lex.find(text) if not _inside(m, none_spans)]

    # Window in which a drug's dose and frequency are searched: up to the next drug or lab
    # mention, or the next semicolon.
    boundaries = [m.start for m in matches if m.kind in ("drug", "lab")]
    finding_spans: list[tuple[int, int]] = []
    finding_matches: list[Match] = []
    procedure_spans: list[tuple[int, int]] = []

    for i, m in enumerate(matches):
        if m.kind == "drug":
            slots.meds.append(_med_mention(text, matches, i, boundaries))
        elif m.kind in ("diagnosis", "symptom"):
            finding_matches.append(m)
            finding_spans.append((m.start, m.end))
        elif m.kind == "procedure":
            slots.procedures.append(ProcedureMention(m.canonical, m.start, m.end))
            procedure_spans.append((m.start, m.end))
            site = lex.section("procedure")[m.canonical].get("site")
            if site:
                lat = laterality_before(text, m.start) or laterality_after(
                    text, m.end, _next_site_start(matches, i)
                )
                slots.sites.append(SiteMention(site, lat, m.start, m.end, implied=True))
        elif m.kind == "site":
            lat = laterality_before(text, m.start) or laterality_after(
                text, m.end, _next_site_start(matches, i)
            )
            slots.sites.append(SiteMention(m.canonical, lat, m.start, m.end))
        elif m.kind == "lab":
            slots.labs.append(_lab_mention(text, m))
        elif m.kind == "allergen":
            slots.allergies.append(AllergyMention(m.canonical, m.start, m.end))

    for m, negated in zip(finding_matches, negated_mentions(text, finding_spans), strict=True):
        slots.findings.append(FindingMention(m.canonical, m.kind, negated, m.start, m.end))

    for raw in find_dates(text):
        if raw.rel_kind:
            event = "other"
        else:
            event = _event_for(text, raw.start, raw.end, procedure_spans)
        slots.dates.append(DateMention(raw, event))
    return slots


def _next_site_start(matches: list[Match], i: int) -> int | None:
    return next((x.start for x in matches[i + 1 :] if x.kind in ("site", "procedure")), None)


def _inside(m: Match, spans: list[tuple[int, int]]) -> bool:
    return any(s <= m.start and m.end <= e for s, e in spans)


def _med_mention(text: str, matches: list[Match], i: int, boundaries: list[int]) -> MedMention:
    m = matches[i]
    limit = min([b for b in boundaries if b >= m.end] + [len(text)])
    semi = text.find(";", m.end)
    if semi != -1:
        limit = min(limit, semi)
    window = text[m.end : limit]
    dm = DOSE_RE.search(window)
    dose = Dose.from_parts(dm.group(1), dm.group(2)) if dm else None
    if dose is None:
        prev_end = matches[i - 1].end if i > 0 else 0
        bm = _DOSE_BEFORE_RE.search(text[prev_end : m.start])
        if bm:
            dose = Dose.from_parts(bm.group(1), bm.group(2))
    return MedMention(m.canonical, m.start, m.end, dose, parse_frequency(window))


def _lab_mention(text: str, m: Match) -> LabMention:
    vm = _LAB_VALUE_RE.match(text[m.end : m.end + 30])
    if not vm:
        return LabMention(m.canonical, None, None, m.start, m.end)
    return LabMention(
        m.canonical, Decimal(vm.group(1)), normalize_unit(vm.group(2)), m.start, m.end
    )
