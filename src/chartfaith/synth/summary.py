"""Reference summaries: 8-14 atomic claims per encounter, each backed by the chart."""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from chartfaith.synth.phrases import (
    GENERIC_PAIRS,
    random_style,
    render,
    surface,
)
from chartfaith.synth.records import Record

MIN_CLAIMS = 8
MAX_CLAIMS = 14


@dataclass
class GenUnit:
    """A summary claim plus the structured facts it was rendered from."""

    id: str
    kind: str
    facts: dict
    entity: str
    text: str = ""
    extra: dict = field(default_factory=dict)

    def rerender(self, **changes) -> str:
        return render(self.kind, {**self.facts, **changes})


def _unit(counter: list[int], kind: str, facts: dict, entity: str) -> GenUnit:
    counter[0] += 1
    unit = GenUnit(f"u{counter[0]:02d}", kind, facts, entity)
    unit.text = render(kind, facts)
    return unit


def build_units(rng: random.Random, rec: Record) -> tuple[list[GenUnit], list[GenUnit], int]:
    """(mandatory units, optional units, desired claim count), each list in summary order."""
    n = [0]
    style = lambda: random_style(rng)  # noqa: E731
    mandatory: list[GenUnit] = []
    optional: list[GenUnit] = []

    dx_name = lambda d: surface(rng, "diagnosis", d, 0.0)  # noqa: E731
    mandatory.append(
        _unit(
            n,
            "admission",
            {"date": rec.admit.isoformat(), "date_style": style(), "dx": dx_name(rec.dxs[0])},
            "date:admission",
        )
    )
    mandatory.append(
        _unit(
            n,
            "dx",
            {
                "lead": rng.choice(["Final diagnosis was ", "Diagnosed with ", "Treated for "]),
                "dx": dx_name(rec.dxs[0]),
            },
            f"finding:{rec.dxs[0]}",
        )
    )
    for dx in rec.dxs[1:]:
        optional.append(
            _unit(
                n,
                "dx",
                {
                    "lead": rng.choice(["Also diagnosed with ", "Secondary diagnosis was "]),
                    "dx": dx_name(dx),
                },
                f"finding:{dx}",
            )
        )

    for p in rec.procs:
        mandatory.append(
            _unit(
                n,
                "proc",
                {
                    "lat": p.lat,
                    "proc": surface(rng, "procedure", p.name, 0.0),
                    "proc_canonical": p.name,
                    "site": p.site,
                    "date": p.when.isoformat(),
                    "date_style": style(),
                },
                f"site:{p.site}",
            )
        )

    symptoms = list(rec.symptoms)
    rng.shuffle(symptoms)
    for concept, present in symptoms[:3]:
        name = surface(rng, "symptom", concept, 0.0)
        if present:
            lead, tail = rng.choice([("Reported ", ""), ("Presented with ", "")])
        else:
            lead, tail = rng.choice(
                [("Denied ", ""), ("No ", " during the stay"), ("Was negative for ", "")]
            )
        optional.append(
            _unit(
                n,
                "symptom",
                {"lead": lead, "name": name, "tail": tail, "present": present, "concept": concept},
                f"finding:{concept}",
            )
        )

    days = rec.progress_days
    postop_pool = [(d, s) for d in days for s in rec.symptom_days[d]]
    for day, concept in rng.sample(postop_pool, min(2, len(postop_pool))):
        optional.append(
            _unit(
                n,
                "postop",
                {
                    "name": surface(rng, "symptom", concept, 0.0),
                    "concept": concept,
                    "present": dict(rec.symptoms)[concept],
                    "day_kind": rec.day_kind,
                    "day": day,
                    "form": "rel",
                    "date": (rec.surgery or rec.admit).isoformat(),
                    "date_style": style(),
                    "anchor": (rec.surgery or rec.admit).isoformat(),
                },
                f"finding:{concept}",
            )
        )

    for lab in rec.labs[:2]:
        optional.append(
            _unit(
                n,
                "lab",
                {
                    "name": surface(rng, "lab", lab.lab, 0.3),
                    "value": lab.value,
                    "unit": lab.unit,
                    "tail": rng.choice(["on admission", "at admission"]),
                    "lab": lab.lab,
                },
                f"lab:{lab.lab}",
            )
        )

    if rec.allergies:
        allergen, reaction = rec.allergies[0]
        mandatory.append(
            _unit(
                n,
                "allergy",
                {
                    "mode": "allergic",
                    "allergen": surface(rng, "allergen", allergen, 0.0),
                    "reaction": reaction,
                    "none_text": "",
                },
                f"allergy:{allergen}",
            )
        )
    else:
        mandatory.append(
            _unit(
                n,
                "allergy",
                {
                    "mode": "none",
                    "allergen": "",
                    "reaction": "",
                    "none_text": rng.choice(["No known drug allergies", "No known allergies"]),
                },
                "allergy:none",
            )
        )

    meds = list(rec.meds)
    rng.shuffle(meds)
    for i, m in enumerate(meds[:5]):
        facts = {
            "lead": rng.choice(["Discharged on ", "Continued ", "Started "]),
            "name": surface(rng, "drug", m.drug, 0.15),
            "dose": m.dose,
            "unit": m.unit,
            "freq": m.freq if rng.random() < 0.7 else _word_freq(m.freq),
            "prn": m.prn,
            "drug": m.drug,
        }
        unit = _unit(n, "med", facts, f"med:{m.drug}")
        (mandatory if i < 3 else optional).append(unit)

    for g in rec.generics:
        optional.append(_unit(n, "generic", {"text": GENERIC_PAIRS[g][1]}, "generic"))

    mandatory.append(
        _unit(
            n,
            "followup",
            {"clinic": rec.clinic, "date": rec.followup.isoformat(), "date_style": style()},
            "date:followup",
        )
    )
    mandatory.append(
        _unit(
            n,
            "discharge",
            {
                "date": rec.discharge.isoformat(),
                "date_style": style(),
                "cond": rng.choice(["stable", "good", "fair"]),
            },
            "date:discharge",
        )
    )
    want = rng.choices(range(MIN_CLAIMS, MAX_CLAIMS + 1), weights=[1, 2, 3, 4, 3, 2, 1])[0]
    return mandatory, optional, want


def _word_freq(code: str) -> str:
    from chartfaith.synth.phrases import FREQ_WORDS

    return FREQ_WORDS.get(code, code)


_ORDER = [
    "admission",
    "dx",
    "proc",
    "postop",
    "symptom",
    "lab",
    "allergy",
    "med",
    "generic",
    "followup",
    "discharge",
]


def arrange(rng: random.Random, chosen: list[GenUnit]) -> list[list[GenUnit]]:
    """Order units for reading and pair some medication units into "Started A and B" sentences."""
    chosen = sorted(chosen, key=lambda u: (_ORDER.index(u.kind), u.id))
    meds = [u for u in chosen if u.kind == "med"]
    pair = None
    if len(meds) >= 2 and rng.random() < 0.5:
        first, second = meds[0], meds[1]
        first.facts["lead"], second.facts["lead"] = "Started ", ""
        first.text, second.text = first.rerender(), second.rerender()
        pair = (first, second)
    sentences: list[list[GenUnit]] = []
    for unit in chosen:
        if pair and unit is pair[1]:
            continue
        sentences.append([unit, pair[1]] if pair and unit is pair[0] else [unit])
    return sentences
