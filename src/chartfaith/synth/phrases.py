"""Surface forms for the synthetic chart and summary: dates, doses, names and claim templates."""

from __future__ import annotations

import random
from datetime import date
from decimal import Decimal

from chartfaith.lexicon import get_lexicon

MONTH_NAMES = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]
DATE_STYLES = ("iso", "long", "us")

# Equivalent spellings of a frequency, used for meaning-preserving paraphrases.
FREQ_ALTERNATIVES = {
    "BID": ["q12h", "twice daily"],
    "twice daily": ["BID", "q12h"],
    "q12h": ["BID", "twice daily"],
    "TID": ["q8h", "three times daily"],
    "three times daily": ["TID", "q8h"],
    "q8h": ["TID", "three times daily"],
    "QID": ["q6h", "four times daily"],
    "four times daily": ["QID", "q6h"],
    "q6h": ["QID", "four times daily"],
    "daily": ["once daily", "QD"],
    "once daily": ["daily", "QD"],
    "qHS": ["at bedtime"],
}
FREQ_WORDS = {"BID": "twice daily", "TID": "three times daily", "QID": "four times daily"}


def fmt_date(d: date, style: str) -> str:
    if style == "iso":
        return d.isoformat()
    if style == "long":
        return f"{MONTH_NAMES[d.month - 1]} {d.day}, {d.year}"
    return f"{d.month:02d}/{d.day:02d}/{d.year}"


def random_style(rng: random.Random) -> str:
    return rng.choices(DATE_STYLES, weights=[6, 2, 2])[0]


def fmt_num(value: Decimal | float | int | str) -> str:
    text = f"{Decimal(str(value)).normalize():f}"
    return text


def surface(rng: random.Random, kind: str, canonical: str, abbr_p: float = 0.0) -> str:
    """A written form of a lexicon term: a full name, or an abbreviation with probability abbr_p."""
    spec = get_lexicon().section(kind)[canonical]
    abbrs = spec.get("abbr", [])
    if abbrs and rng.random() < abbr_p:
        return rng.choice(abbrs)
    return rng.choice([canonical, *spec.get("terms", [])])


def cap(text: str) -> str:
    return text[:1].upper() + text[1:]


def freq_text(code: str, prn: bool, word_p: float, rng: random.Random) -> str:
    shown = FREQ_WORDS[code] if code in FREQ_WORDS and rng.random() < word_p else code
    return f"{shown} PRN" if prn else shown


def alt_dose(dose: str, unit: str) -> tuple[str, str] | None:
    v = Decimal(dose)
    if unit == "mg" and v >= 100 and v % 100 == 0:
        return fmt_num(v / 1000), "g"
    if unit == "mg" and v < 1:
        return fmt_num(v * 1000), "mcg"
    if unit == "g":
        return fmt_num(v * 1000), "mg"
    if unit == "mcg" and v >= 100:
        return fmt_num(v / 1000), "mg"
    return None


# --------------------------------------------------------------------- claim templates


def render(kind: str, f: dict) -> str:
    return _RENDERERS[kind](f)


def _med(f: dict) -> str:
    freq = f"{f['freq']} PRN" if f["prn"] else f["freq"]
    return f"{f['lead']}{f['name']} {f['dose']} {f['unit']} {freq}"


def _allergy(f: dict) -> str:
    if f["mode"] == "none":
        return f["none_text"]
    return f"Allergic to {f['allergen']} ({f['reaction']})"


def _lab(f: dict) -> str:
    unit = f["unit"]
    value = f"{f['value']}{unit}" if unit == "%" else f"{f['value']} {unit}".strip()
    return f"{cap(f['name'])} was {value} {f['tail']}"


def _symptom(f: dict) -> str:
    return f"{f['lead']}{f['name']}{f['tail']}"


def when_text(f: dict) -> str:
    if f["form"] == "abs":
        return fmt_date(date.fromisoformat(f["date"]), f["date_style"])
    return f"post-op day {f['day']}" if f["day_kind"] == "pod" else f"hospital day {f['day']}"


def _postop(f: dict) -> str:
    lead = "Reported" if f["present"] else "No"
    return f"{lead} {f['name']} on {when_text(f)}"


def _proc(f: dict) -> str:
    when = fmt_date(date.fromisoformat(f["date"]), f["date_style"])
    return f"Underwent {f['lat']} {f['proc']} on {when}"


def _admission(f: dict) -> str:
    when = fmt_date(date.fromisoformat(f["date"]), f["date_style"])
    return f"Admitted on {when} with {f['dx']}"


def _dx(f: dict) -> str:
    return f"{f['lead']}{f['dx']}"


def _followup(f: dict) -> str:
    when = fmt_date(date.fromisoformat(f["date"]), f["date_style"])
    return f"Follow-up with {f['clinic']} on {when}"


def _discharge(f: dict) -> str:
    when = fmt_date(date.fromisoformat(f["date"]), f["date_style"])
    return f"Discharged home on {when} in {f['cond']} condition"


def _generic(f: dict) -> str:
    return f["text"]


_RENDERERS = {
    "med": _med,
    "allergy": _allergy,
    "lab": _lab,
    "symptom": _symptom,
    "postop": _postop,
    "proc": _proc,
    "admission": _admission,
    "dx": _dx,
    "followup": _followup,
    "discharge": _discharge,
    "generic": _generic,
}

# Each generic claim has a chart sentence with the same content words.
GENERIC_PAIRS = [
    (
        "Counseled on low-salt diet and daily weights",
        "The patient was counseled on a low-salt diet and daily weights",
    ),
    (
        "Return precautions reviewed with patient",
        "Return precautions were reviewed with the patient",
    ),
    (
        "Physical therapy recommended after discharge",
        "Physical therapy was recommended after discharge",
    ),
    (
        "Medication list reconciled and reviewed with patient",
        "The medication list was reconciled and reviewed with the patient",
    ),
]
