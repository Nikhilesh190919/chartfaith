"""Normalization of doses, frequencies and dates into comparable values."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from fractions import Fraction

# --------------------------------------------------------------------------- doses

_UNIT_TABLE: dict[str, tuple[str, Decimal]] = {
    # unit text (lower case) -> (dimension, factor to the dimension's base unit)
    "mg": ("mass", Decimal(1)),
    "milligram": ("mass", Decimal(1)),
    "milligrams": ("mass", Decimal(1)),
    "microgram": ("mass", Decimal("0.001")),
    "micrograms": ("mass", Decimal("0.001")),
    "milliequivalent": ("meq", Decimal(1)),
    "milliequivalents": ("meq", Decimal(1)),
    "milliliter": ("volume", Decimal(1)),
    "milliliters": ("volume", Decimal(1)),
    "g": ("mass", Decimal(1000)),
    "gm": ("mass", Decimal(1000)),
    "gram": ("mass", Decimal(1000)),
    "grams": ("mass", Decimal(1000)),
    "mcg": ("mass", Decimal("0.001")),
    "ug": ("mass", Decimal("0.001")),
    "µg": ("mass", Decimal("0.001")),
    "unit": ("unit", Decimal(1)),
    "units": ("unit", Decimal(1)),
    "iu": ("unit", Decimal(1)),
    "meq": ("meq", Decimal(1)),
    "ml": ("volume", Decimal(1)),
}

# A number with optional thousands separators ("1,000") and the unit names a dose can use.
NUMBER_PATTERN = r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
UNIT_PATTERN = (
    r"(milligrams?|micrograms?|milliequivalents?|milliliters?|"
    r"mcg|µg|ug|mg|gm|grams?|g|units?|iu|meq|ml)"
)
DOSE_RE = re.compile(rf"(?<![\w.,]){NUMBER_PATTERN}\s*{UNIT_PATTERN}(?![\w/])", re.IGNORECASE)


@dataclass(frozen=True)
class Dose:
    """An amount in the base unit of its dimension (mg for mass), so 1 g equals 1000 mg."""

    amount: Decimal
    dimension: str

    @classmethod
    def from_parts(cls, value: str | Decimal, unit: str) -> Dose:
        dimension, factor = _UNIT_TABLE[unit.lower()]
        return cls(Decimal(str(value).replace(",", "")) * factor, dimension)

    @classmethod
    def parse(cls, text: str) -> Dose | None:
        m = DOSE_RE.search(text)
        return cls.from_parts(m.group(1), m.group(2)) if m else None

    def __str__(self) -> str:
        base = {"mass": "mg", "unit": "units", "meq": "mEq", "volume": "mL"}[self.dimension]
        return f"{self.amount.normalize():f} {base}"


# ----------------------------------------------------------------------- frequencies


@dataclass(frozen=True)
class Frequency:
    """Doses per day plus a PRN flag. `per_day` is None for a bare PRN."""

    per_day: Fraction | None
    prn: bool = False

    def __str__(self) -> str:
        rate = "as needed" if self.per_day is None else f"{self.per_day}/day"
        return f"{rate} PRN" if self.prn and self.per_day is not None else rate


_Q_HOURS = re.compile(r"\bq\.?\s*(\d{1,2})\s*h(?:r|rs|ours?)?\b", re.IGNORECASE)
_FIXED_FREQ: list[tuple[re.Pattern[str], Fraction]] = [
    (re.compile(p, re.IGNORECASE), Fraction(v))
    for p, v in [
        (r"\b(?:QID|q\.i\.d\.|four times (?:a |per )?(?:day|daily)|4x daily|4 times daily)\b", 4),
        (r"\b(?:TID|t\.i\.d\.|three times (?:a |per )?(?:day|daily)|3x daily|3 times daily)\b", 3),
        (
            r"\b(?:BID|b\.i\.d\.|twice (?:a |per )?(?:day|daily)|two times (?:a )?(?:day|daily))\b",
            2,
        ),
        (r"\b(?:2x daily|2 times daily)\b", 2),
        (
            r"\b(?:once (?:a |per )?(?:day|daily)|QD|every day|daily|qAM|qPM|qHS|nightly|"
            r"at bedtime)\b",
            1,
        ),
    ]
]
_WEEKLY = re.compile(r"\b(?:once weekly|weekly)\b", re.IGNORECASE)
_PRN = re.compile(r"\b(?:PRN|as needed)\b", re.IGNORECASE)


def parse_frequency(text: str) -> Frequency | None:
    prn = bool(_PRN.search(text))
    per_day: Fraction | None = None
    m = _Q_HOURS.search(text)
    if m and int(m.group(1)) > 0:
        per_day = Fraction(24, int(m.group(1)))
    else:
        for pattern, value in _FIXED_FREQ:
            if pattern.search(text):
                per_day = value
                break
        else:
            if _WEEKLY.search(text):
                per_day = Fraction(1, 7)
    if per_day is None and not prn:
        return None
    return Frequency(per_day, prn)


def frequencies_agree(a: Frequency, b: Frequency) -> bool:
    if a.prn != b.prn:
        return False
    if a.per_day is None or b.per_day is None:
        return True
    return a.per_day == b.per_day


# ----------------------------------------------------------------------------- dates

_MONTHS = {
    name: i
    for i, names in enumerate(
        [
            ("jan", "january"),
            ("feb", "february"),
            ("mar", "march"),
            ("apr", "april"),
            ("may",),
            ("jun", "june"),
            ("jul", "july"),
            ("aug", "august"),
            ("sep", "sept", "september"),
            ("oct", "october"),
            ("nov", "november"),
            ("dec", "december"),
        ],
        start=1,
    )
    for name in names
}
_MONTH_NAMES = "|".join(sorted(_MONTHS, key=len, reverse=True))

_DATE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("iso", re.compile(r"(?<![\d-])(\d{4})-(\d{2})-(\d{2})(?![\d-])")),
    ("us", re.compile(r"(?<![\d/])(\d{1,2})/(\d{1,2})/(\d{4})(?![\d/])")),
    (
        "mdy",
        re.compile(rf"\b({_MONTH_NAMES})\.?\s+(\d{{1,2}})(?:st|nd|rd|th)?,?\s+(\d{{4}})\b", re.I),
    ),
    ("dmy", re.compile(rf"\b(\d{{1,2}})\s+({_MONTH_NAMES})\.?,?\s+(\d{{4}})\b", re.I)),
    ("pod", re.compile(r"\b(?:post[- ]?op(?:erative)?\s+day|POD)\s*#?\s*(\d{1,3})\b", re.I)),
    ("hd", re.compile(r"\b(?:hospital\s+day|HD)\s*#?\s*(\d{1,3})\b", re.I)),
]


@dataclass(frozen=True)
class RawDate:
    """A date expression found in text: absolute (`iso` set) or relative (`rel_kind` set)."""

    start: int
    end: int
    iso: date | None = None
    rel_kind: str | None = None  # "pod" or "hd"
    rel_days: int = 0


def find_dates(text: str) -> list[RawDate]:
    found: list[RawDate] = []
    for kind, pattern in _DATE_PATTERNS:
        for m in pattern.finditer(text):
            try:
                raw = _build(kind, m)
            except ValueError:
                continue
            if not any(raw.start < f.end and f.start < raw.end for f in found):
                found.append(raw)
    return sorted(found, key=lambda r: r.start)


def _build(kind: str, m: re.Match[str]) -> RawDate:
    if kind == "iso":
        d = date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    elif kind == "us":
        d = date(int(m.group(3)), int(m.group(1)), int(m.group(2)))
    elif kind == "mdy":
        d = date(int(m.group(3)), _MONTHS[m.group(1).lower()], int(m.group(2)))
    elif kind == "dmy":
        d = date(int(m.group(3)), _MONTHS[m.group(2).lower()], int(m.group(1)))
    else:
        return RawDate(m.start(), m.end(), None, kind, int(m.group(1)))
    return RawDate(m.start(), m.end(), d)


@dataclass(frozen=True)
class Anchors:
    """Dates that relative expressions are counted from."""

    admission: date | None = None
    surgery: date | None = None
    discharge: date | None = None


def resolve_date(raw: RawDate, anchors: Anchors) -> date | None:
    """Absolute date for `raw`, or None when it is relative and its anchor is unknown.

    Post-op day N is the surgery date plus N days. Hospital day 1 is the admission date, so
    hospital day N is the admission date plus N - 1 days.
    """
    if raw.iso is not None:
        return raw.iso
    if raw.rel_kind == "pod" and anchors.surgery is not None:
        return anchors.surgery + timedelta(days=raw.rel_days)
    if raw.rel_kind == "hd" and anchors.admission is not None:
        return anchors.admission + timedelta(days=raw.rel_days - 1)
    return None
