"""Structured records for fictional patients: the ground truth the chart is rendered from."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal

from chartfaith.lexicon import get_lexicon
from chartfaith.synth.phrases import fmt_num

MCG_DRUGS = ["levothyroxine", "digoxin", "tiotropium", "cyanocobalamin"]
MAX_PROGRESS_DAYS = 3


@dataclass
class Med:
    drug: str
    dose: str  # plain number text, e.g. "12.5"
    unit: str
    freq: str  # BID, q8h, daily ...
    prn: bool
    route: str


@dataclass
class Proc:
    name: str
    site: str
    lat: str
    when: date


@dataclass
class Lab:
    lab: str
    value: str
    unit: str


@dataclass
class Record:
    id: str
    age: int
    sex: str
    admit: date
    discharge: date
    dxs: list[str]
    pmh: list[str]
    procs: list[Proc]
    meds: list[Med]
    allergies: list[tuple[str, str]]
    labs: list[Lab]
    symptoms: list[tuple[str, bool]]  # (concept, present)
    symptom_days: dict[int, list[str]] = field(default_factory=dict)
    generics: list[int] = field(default_factory=list)
    followup: date = date(2025, 1, 1)
    clinic: str = "primary care"

    @property
    def day_kind(self) -> str:
        return "pod" if self.procs else "hd"

    @property
    def surgery(self) -> date | None:
        return self.procs[0].when if self.procs else None

    @property
    def progress_days(self) -> list[int]:
        if self.procs:
            last = (self.discharge - self.procs[0].when).days
            return list(range(1, min(MAX_PROGRESS_DAYS, last) + 1))
        return list(range(1, MAX_PROGRESS_DAYS + 1))


CLINICS = [
    "cardiology",
    "orthopedics",
    "primary care",
    "nephrology",
    "general surgery",
    "pulmonology",
    "endocrinology",
    "neurology",
]
ROUTES_HOME = {"PO", "INH", "SC"}


def make_med(rng: random.Random, drug: str) -> Med:
    spec = get_lexicon().section("drug")[drug]
    freq = rng.choice(spec["freqs"])
    prn = freq.endswith(" PRN")
    return Med(
        drug,
        fmt_num(rng.choice(spec["doses"])),
        spec["unit"],
        freq.removesuffix(" PRN"),
        prn,
        spec.get("route", "PO"),
    )


def make_record(rng: random.Random, index: int) -> Record:
    lex = get_lexicon()
    dx_spec = lex.section("diagnosis")
    proc_spec = lex.section("procedure")
    acute = [d for d, s in dx_spec.items() if not s.get("chronic")]
    chronic = [d for d, s in dx_spec.items() if s.get("chronic")]

    n_procs = rng.choices([0, 1, 2], weights=[2, 5, 3])[0]
    los = rng.randint(3 if n_procs == 2 else 2, 9)
    admit = date(2025, 1, 1) + timedelta(days=rng.randint(0, 330))
    discharge = admit + timedelta(days=los)

    procs: list[Proc] = []
    first_offset = rng.randint(0, 1)
    for k, name in enumerate(rng.sample(sorted(proc_spec), n_procs)):
        site = proc_spec[name]["site"]
        lat = rng.choice(["left", "right"])
        if name in ("carpal tunnel release", "cataract extraction") and rng.random() < 0.2:
            lat = "bilateral"
        procs.append(Proc(name, site, lat, admit + timedelta(days=first_offset + k)))

    if procs:
        dxs = [rng.choice(proc_spec[procs[0].name]["dx"])]
    else:
        dxs = [rng.choice(acute)]
    for _ in range(rng.choice([0, 1, 1, 2]) if len(dxs) < 3 else 0):
        extra = rng.choice(acute + chronic[:4])
        if extra not in dxs:
            dxs.append(extra)
    pmh = rng.sample([c for c in chronic if c not in dxs], rng.randint(2, 3))

    med_names: list[str] = []
    for dx in dxs:
        typical = [d for d in dx_spec[dx].get("drugs", []) if d not in med_names]
        med_names += rng.sample(typical, min(len(typical), rng.randint(1, 2)))
    all_drugs = sorted(lex.section("drug"))
    target = rng.randint(3, 8)
    if rng.random() < 0.4:
        mcg = rng.choice(MCG_DRUGS)
        if mcg not in med_names:
            med_names.append(mcg)
    while len(med_names) < target:
        pick = rng.choice(all_drugs)
        if pick not in med_names:
            med_names.append(pick)
    med_names = med_names[: max(target, 3)]
    meds = [make_med(rng, d) for d in med_names]

    allergens = sorted(lex.section("allergen"))
    allergies: list[tuple[str, str]] = []
    if rng.random() < 0.45:
        for a in rng.sample(allergens, rng.randint(1, 2)):
            allergies.append((a, rng.choice(lex.section("allergen")[a]["reactions"])))

    labs = []
    lab_spec = lex.section("lab")
    for name in rng.sample(sorted(lab_spec), rng.randint(1, 3)):
        spec = lab_spec[name]
        lo, hi = spec["range"]
        value = Decimal(str(round(rng.uniform(lo, hi), spec["decimals"])))
        labs.append(Lab(name, fmt_num(f"{value:.{spec['decimals']}f}"), spec["unit"]))

    symptoms = [(s, rng.random() < 0.5) for s in rng.sample(sorted(lex.section("symptom")), 4)]
    record = Record(
        id=f"E{index:03d}",
        age=rng.randint(28, 88),
        sex=rng.choice(["man", "woman"]),
        admit=admit,
        discharge=discharge,
        dxs=dxs,
        pmh=pmh,
        procs=procs,
        meds=meds,
        allergies=allergies,
        labs=labs,
        symptoms=symptoms,
        generics=rng.sample(range(4), 2),
        followup=discharge + timedelta(days=rng.randint(7, 21)),
        clinic=rng.choice(CLINICS),
    )
    for day in record.progress_days:
        record.symptom_days[day] = [s for s, _ in rng.sample(symptoms, rng.randint(1, 2))]
    return record
