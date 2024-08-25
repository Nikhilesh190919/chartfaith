"""The seeded perturbation plan: which claims of the drafted summaries are wrong, and how."""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal

from chartfaith.lexicon import get_lexicon
from chartfaith.schemas import Notes, Planted
from chartfaith.slots import extract_slots
from chartfaith.synth.phrases import (
    DATE_STYLES,
    FREQ_ALTERNATIVES,
    alt_dose,
    fmt_num,
    surface,
)
from chartfaith.synth.records import Record
from chartfaith.synth.summary import GenUnit

# Planted counts over the whole dataset (the brief's plan).
QUOTAS = {
    "dose_swap": 10,
    "dose_tenfold": 10,
    "dose_other": 40,
    "laterality": 50,
    "negation": 50,
    "date": 40,
    "unsupported_med": 25,
    "unsupported_dx": 15,
    "paraphrase": 40,
}


@dataclass
class EncounterContext:
    rec: Record
    notes: Notes
    units: list[GenUnit]
    note_keys: set[str] = field(default_factory=set)
    used: set[str] = field(default_factory=set)
    plan: list[Planted] = field(default_factory=list)

    def __post_init__(self) -> None:
        for sentence in self.notes.sentences:
            self.note_keys |= extract_slots(sentence.text).entity_keys()


Change = tuple[str, str, str]  # (replacement text, detail, entity)


# ------------------------------------------------------------------------ perturbations


def dose_swap(
    ctx: EncounterContext, u: GenUnit, rng: random.Random, want_unit: str
) -> Change | None:
    if u.kind != "med" or u.facts["unit"] != want_unit:
        return None
    new_unit = "mg" if want_unit == "mcg" else "mcg"
    text = u.rerender(unit=new_unit)
    return text, f"{u.facts['dose']} {want_unit} -> {u.facts['dose']} {new_unit}", u.entity


def dose_tenfold(ctx: EncounterContext, u: GenUnit, rng: random.Random) -> Change | None:
    if u.kind != "med":
        return None
    value = Decimal(u.facts["dose"])
    new = value * 10 if (rng.random() < 0.7 or value < 20) else value / 10
    return (
        u.rerender(dose=fmt_num(new)),
        f"{fmt_num(value)} -> {fmt_num(new)} {u.facts['unit']}",
        u.entity,
    )


def dose_other(ctx: EncounterContext, u: GenUnit, rng: random.Random) -> Change | None:
    if u.kind != "med":
        return None
    spec = get_lexicon().section("drug")[u.facts["drug"]]
    value = Decimal(u.facts["dose"])
    banned = {value, value * 10, value / 10}
    options = [Decimal(str(d)) for d in spec["doses"] if Decimal(str(d)) not in banned]
    new = rng.choice(options) if options else value * 2
    return (
        u.rerender(dose=fmt_num(new)),
        f"{fmt_num(value)} -> {fmt_num(new)} {u.facts['unit']}",
        u.entity,
    )


def laterality(ctx: EncounterContext, u: GenUnit, rng: random.Random) -> Change | None:
    if u.kind != "proc":
        return None
    old = u.facts["lat"]
    options = {
        "left": ["right", "right", "bilateral"],
        "right": ["left", "left", "bilateral"],
        "bilateral": ["left", "right"],
    }[old]
    new = rng.choice(options)
    return u.rerender(lat=new), f"{old} -> {new}", u.entity


def negation(ctx: EncounterContext, u: GenUnit, rng: random.Random) -> Change | None:
    if u.kind == "symptom":
        present = not u.facts["present"]
        if present:
            changes = {
                "present": True,
                "lead": rng.choice(["Reported ", "Presented with "]),
                "tail": "",
            }
        else:
            changes = {"present": False, "lead": "Denied ", "tail": ""}
        return u.rerender(**changes), f"present={not present} -> present={present}", u.entity
    if u.kind == "postop":
        present = not u.facts["present"]
        return u.rerender(present=present), f"present={not present} -> present={present}", u.entity
    if u.kind == "allergy" and u.facts["mode"] == "allergic":
        text = u.rerender(mode="none", none_text="No known drug allergies")
        return text, f"allergic to {u.facts['allergen']} -> no known allergies", "allergy:none"
    return None


def _postop_abs(facts: dict, day: int) -> str:
    anchor = date.fromisoformat(facts["anchor"])
    offset = day if facts["day_kind"] == "pod" else day - 1
    return (anchor + timedelta(days=offset)).isoformat()


def shift_date(ctx: EncounterContext, u: GenUnit, rng: random.Random) -> Change | None:
    if u.kind in ("admission", "discharge", "followup", "proc"):
        old = date.fromisoformat(u.facts["date"])
        forbidden = {p.when for p in ctx.rec.procs} | {old}
        new = old + timedelta(days=rng.choice([-4, -3, -2, -1, 1, 2, 3, 4, 5]))
        while new in forbidden:
            new += timedelta(days=1)
        return u.rerender(date=new.isoformat()), f"{old} -> {new}", u.entity
    if u.kind == "postop":
        documented = [
            d for d in ctx.rec.progress_days if u.facts["concept"] in ctx.rec.symptom_days[d]
        ]
        day = max(documented + ctx.rec.progress_days) + rng.randint(1, 3)
        return u.rerender(day=day), f"day {u.facts['day']} -> day {day}", u.entity
    return None


def unsupported_med(ctx: EncounterContext, u: GenUnit, rng: random.Random) -> Change | None:
    if u.kind != "med":
        return None
    lex = get_lexicon().section("drug")
    absent = [d for d in sorted(lex) if f"med:{d}" not in ctx.note_keys]
    drug = rng.choice(absent)
    freq = rng.choice(lex[drug]["freqs"])
    facts = {
        "name": surface(rng, "drug", drug, 0.0),
        "dose": fmt_num(rng.choice(lex[drug]["doses"])),
        "unit": lex[drug]["unit"],
        "freq": freq.removesuffix(" PRN"),
        "prn": freq.endswith(" PRN"),
        "drug": drug,
    }
    return u.rerender(**facts), f"{u.facts['drug']} -> {drug} (not in chart)", f"med:{drug}"


def unsupported_dx(ctx: EncounterContext, u: GenUnit, rng: random.Random) -> Change | None:
    if u.kind != "dx":
        return None
    lex = get_lexicon().section("diagnosis")
    absent = [d for d in sorted(lex) if f"finding:{d}" not in ctx.note_keys]
    dx = rng.choice(absent)
    return (
        u.rerender(dx=surface(rng, "diagnosis", dx, 0.0)),
        f"added {dx} (not in chart)",
        f"finding:{dx}",
    )


def paraphrase(ctx: EncounterContext, u: GenUnit, rng: random.Random) -> Change | None:
    f = u.facts
    if u.kind == "med":
        options: list[dict] = []
        alt = alt_dose(f["dose"], f["unit"])
        if alt:
            options.append({"dose": alt[0], "unit": alt[1]})
        if f["freq"] in FREQ_ALTERNATIVES:
            options.append({"freq": rng.choice(FREQ_ALTERNATIVES[f["freq"]])})
        if not options:
            return None
        changes = rng.choice(options)
        return u.rerender(**changes), "equivalent " + ", ".join(changes), u.entity
    if u.kind == "proc":
        lat = {"left": "L", "right": "R", "bilateral": "bilat"}[f["lat"]]
        return u.rerender(lat=lat), f"{f['lat']} -> {lat}", u.entity
    if u.kind in ("admission", "discharge", "followup"):
        style = rng.choice([s for s in DATE_STYLES if s != f["date_style"]])
        return u.rerender(date_style=style), f"date style {f['date_style']} -> {style}", u.entity
    if u.kind == "symptom":
        if f["present"]:
            return u.rerender(lead="Endorsed ", tail=""), "reported -> endorsed", u.entity
        return u.rerender(lead="Free of ", tail=""), "denied -> free of", u.entity
    if u.kind == "postop":
        return (
            u.rerender(form="abs", date=_postop_abs(f, f["day"]), date_style="iso"),
            "relative day -> absolute date",
            u.entity,
        )
    return None


# ------------------------------------------------------------------------------ planner


def plan_dataset(rng: random.Random, contexts: list[EncounterContext]) -> None:
    """Assign every quota to distinct claims, appending Planted rows to each context."""
    pool = [(c, u) for c in contexts for u in c.units]

    def take(
        kind: str, quota: int, fn, kinds: tuple[str, ...], cap_per_kind: dict | None = None
    ) -> None:
        candidates = [(c, u) for c, u in pool if u.kind in kinds and u.id not in c.used]
        rng.shuffle(candidates)
        done, per_kind = 0, {}
        for c, u in candidates:
            if done == quota:
                break
            if u.id in c.used:
                continue
            if cap_per_kind and per_kind.get(u.kind, 0) >= cap_per_kind.get(u.kind, quota):
                continue
            change = fn(c, u, rng)
            if change is None or change[0] == u.text:
                continue
            c.used.add(u.id)
            c.plan.append(
                Planted(
                    unit_id=u.id,
                    type=kind_name[kind],
                    detail=change[1],
                    original=u.text,
                    replacement=change[0],
                    entity=change[2],
                )
            )
            per_kind[u.kind] = per_kind.get(u.kind, 0) + 1
            done += 1
        if done < quota:
            raise RuntimeError(f"only {done} of {quota} eligible claims for {kind}")

    kind_name = {
        "laterality": "laterality",
        "negation": "negation",
        "date": "date",
        "unsupported_med": "unsupported",
        "unsupported_dx": "unsupported",
        "dose_swap_mcg": "dose",
        "dose_swap_mg": "dose",
        "dose_tenfold": "dose",
        "dose_other": "dose",
        "paraphrase": "paraphrase",
    }
    take("laterality", QUOTAS["laterality"], laterality, ("proc",))
    take(
        "negation",
        QUOTAS["negation"],
        negation,
        ("symptom", "postop", "allergy"),
        {"allergy": 12, "postop": 15},
    )
    take(
        "date",
        QUOTAS["date"],
        shift_date,
        ("admission", "discharge", "followup", "proc", "postop"),
        {"proc": 10, "admission": 8, "discharge": 8, "followup": 8, "postop": 10},
    )
    take("unsupported_med", QUOTAS["unsupported_med"], unsupported_med, ("med",))
    take("unsupported_dx", QUOTAS["unsupported_dx"], unsupported_dx, ("dx",))
    take("dose_swap_mcg", 5, lambda c, u, r: dose_swap(c, u, r, "mcg"), ("med",))
    take("dose_swap_mg", 5, lambda c, u, r: dose_swap(c, u, r, "mg"), ("med",))
    take("dose_tenfold", QUOTAS["dose_tenfold"], dose_tenfold, ("med",))
    take("dose_other", QUOTAS["dose_other"], dose_other, ("med",))
    take(
        "paraphrase",
        QUOTAS["paraphrase"],
        paraphrase,
        ("med", "proc", "admission", "discharge", "followup", "symptom", "postop"),
        {
            "med": 20,
            "proc": 6,
            "admission": 2,
            "discharge": 2,
            "followup": 2,
            "symptom": 4,
            "postop": 4,
        },
    )
