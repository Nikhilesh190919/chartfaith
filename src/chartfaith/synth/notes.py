"""Render a structured record as 15-30 clinical note sentences with abbreviations."""

from __future__ import annotations

import random

from chartfaith.lexicon import get_lexicon
from chartfaith.schemas import AnchorDates, Notes, NoteSentence
from chartfaith.synth.phrases import (
    FREQ_ALTERNATIVES,
    GENERIC_PAIRS,
    alt_dose,
    cap,
    fmt_date,
    random_style,
    surface,
)
from chartfaith.synth.records import ROUTES_HOME, Med, Record

MAX_SENTENCES = 30
MIN_SENTENCES = 15


def med_text(rng: random.Random, m: Med, abbr_p: float = 0.35) -> str:
    name = surface(rng, "drug", m.drug, abbr_p)
    dose, unit, freq = m.dose, m.unit, m.freq
    if rng.random() < 0.15 and (alt := alt_dose(dose, unit)):
        dose, unit = alt  # the same dose in another unit, e.g. 500 mg written as 0.5 g
    if freq in FREQ_ALTERNATIVES and rng.random() < 0.25:
        freq = rng.choice(FREQ_ALTERNATIVES[freq])
    freq = f"{freq} PRN" if m.prn else freq
    return f"{name} {dose} {unit} {m.route} {freq}"


def lat_text(rng: random.Random, lat: str) -> str:
    if lat == "bilateral":
        return rng.choice(["bilateral", "bilat"])
    return rng.choice([lat, lat[0].upper()])


def _unit_text(unit: str) -> str:
    return unit if unit == "%" else f" {unit}"


def _list(items: list[str], joiner: str) -> str:
    return items[0] if len(items) == 1 else ", ".join(items[:-1]) + f" {joiner} {items[-1]}"


def render_notes(rng: random.Random, rec: Record) -> Notes:
    lex = get_lexicon()
    # (section, text, optional) rows; optional rows are trimmed first if the chart runs long.
    rows: list[tuple[str, str, bool]] = []

    def add(section: str, text: str, optional: bool = False) -> None:
        rows.append((section, text, optional))

    def D(d) -> str:  # noqa: N802 - short local helper
        return fmt_date(d, random_style(rng))

    dx0 = surface(rng, "diagnosis", rec.dxs[0], 0.5)
    add("H&P", f"Admission date: {D(rec.admit)}.")
    add("H&P", f"{rec.age}-year-old {rec.sex} presents with {dx0}.")
    pmh = [surface(rng, "diagnosis", p, 0.6) for p in rec.pmh]
    add("H&P", f"PMH significant for {_list(pmh, 'and')}.")
    if rec.allergies:
        items = [f"{surface(rng, 'allergen', a, 0.3)} ({r})" for a, r in rec.allergies]
        add(
            "H&P",
            rng.choice([f"Allergies: {', '.join(items)}.", f"Allergic to {_list(items, 'and')}."]),
        )
    else:
        add("H&P", rng.choice(["Allergies: NKDA.", "No known drug allergies."]))
    home = [m for m in rec.meds if m.route in ROUTES_HOME][:3]
    if home:
        add("H&P", f"Home medications: {', '.join(med_text(rng, m) for m in home)}.", True)

    absent = [s for s, present in rec.symptoms if not present]
    present = [s for s, present in rec.symptoms if present]
    ros: list[str] = []
    for p in present:
        p_text = surface(rng, "symptom", p, 0.5)
        if absent and rng.random() < 0.5:
            a_text = surface(rng, "symptom", absent.pop(), 0.5)
            ros.append(f"No {a_text} but reports {p_text}.")
        else:
            ros.append(
                rng.choice(
                    [f"Reports {p_text}.", f"Reports {p_text}; no change in {p_text} since onset."]
                )
            )
    while absent:
        chunk, absent = absent[:2], absent[2:]
        texts = [surface(rng, "symptom", c, 0.5) for c in chunk]
        template = rng.choice(["Denies {}.", "Review of systems negative for {}.", "No {}."])
        ros.append(template.format(_list(texts, "or")))
    for text in ros:
        add("H&P", text)

    if rec.procs:
        p = rec.procs[0]
        add("H&P", f"Exam: {lat_text(rng, p.lat)} {p.site} tenderness and swelling.", True)
    labs = [
        f"{surface(rng, 'lab', x.lab, 0.5)} {x.value}{_unit_text(x.unit)}".strip() for x in rec.labs
    ]
    for i in range(0, len(labs), 2):
        add("H&P", f"Admission labs: {', '.join(labs[i : i + 2])}.")
    for dx in rec.dxs:
        name = surface(rng, "diagnosis", dx, 0.5)
        drug = next(
            (m for m in rec.meds if m.drug in lex.section("diagnosis")[dx].get("drugs", [])), None
        )
        if drug:
            add("H&P", f"A/P: {name}, start {med_text(rng, drug)}.")
        else:
            add("H&P", f"A/P: {name}, supportive care and monitoring.")

    for k, p in enumerate(rec.procs):
        if k == 0:
            add("Operative note", f"Date of surgery: {D(p.when)}.")
        proc_text = surface(rng, "procedure", p.name, 0.5)
        add(
            "Operative note",
            cap(
                f"{lat_text(rng, p.lat)} {proc_text} performed on {D(p.when)} "
                "under general anesthesia."
            ),
        )
        add(
            "Operative note",
            f"EBL {rng.choice([20, 50, 75, 100])} mL, no intraoperative complications.",
        )

    tag = "POD" if rec.procs else "HD"
    for day in rec.progress_days:
        parts = []
        for s in rec.symptom_days[day]:
            is_present = dict(rec.symptoms)[s]
            name = surface(rng, "symptom", s, 0.4)
            parts.append(f"reports {name}" if is_present else f"no {name}")
        sep = rng.choice([" ", "#"])
        add("Progress note", f"{tag}{sep}{day}: {'; '.join(parts)}.")

    for m in rng.sample(rec.meds, min(2, len(rec.meds))):
        add("MAR", f"MAR {fmt_date(rec.admit, 'iso')}: {med_text(rng, m)} given.", True)

    add("Discharge plan", f"Discharge date: {D(rec.discharge)}.")
    meds = [med_text(rng, m) for m in rec.meds]
    add("Discharge plan", f"Discharge medications: {', '.join(meds[:4])}.")
    if len(meds) > 4:
        add("Discharge plan", f"Discharge medications (continued): {', '.join(meds[4:])}.")
    add("Discharge plan", f"Follow-up with {rec.clinic} on {D(rec.followup)}.")
    for g in rec.generics:
        add("Discharge plan", f"{GENERIC_PAIRS[g][0]}.")
    add("Discharge plan", "Condition at discharge: stable.")

    optional = [i for i, r in enumerate(rows) if r[2]]
    while len(rows) > MAX_SENTENCES and optional:
        rows.pop(optional.pop())
        optional = [i for i, r in enumerate(rows) if r[2]]
    sentences = [
        NoteSentence(id=f"s{i:02d}", section=section, text=text)
        for i, (section, text, _) in enumerate(rows, start=1)
    ]
    return Notes(
        encounter_id=rec.id,
        anchors=AnchorDates(admission=rec.admit, surgery=rec.surgery, discharge=rec.discharge),
        sentences=sentences,
    )
