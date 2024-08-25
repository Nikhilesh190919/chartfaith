"""Seeded synthetic encounters: charts, reference summaries and a planted-error plan."""

from __future__ import annotations

import random

from chartfaith.schemas import Dataset, Encounter, RefUnit, compose_summary
from chartfaith.synth.notes import MAX_SENTENCES, MIN_SENTENCES, render_notes
from chartfaith.synth.plan import EncounterContext, plan_dataset
from chartfaith.synth.records import make_record
from chartfaith.synth.summary import MAX_CLAIMS, MIN_CLAIMS, arrange, build_units

N_ENCOUNTERS = 80
TOTAL_CLAIMS = 880
DEV_ENCOUNTERS = 20  # encounters 1-20 tune the similarity baseline and nothing else


def build_dataset(
    seed: int = 7, n: int = N_ENCOUNTERS, total_claims: int = TOTAL_CLAIMS
) -> Dataset:
    rng = random.Random(seed)
    drafts = []
    for i in range(1, n + 1):
        rec = make_record(rng, i)
        notes = render_notes(rng, rec)
        if not MIN_SENTENCES <= len(notes.sentences) <= MAX_SENTENCES:
            raise RuntimeError(f"{rec.id}: {len(notes.sentences)} note sentences")
        mandatory, optional, want = build_units(rng, rec)
        low, high = len(mandatory), min(MAX_CLAIMS, len(mandatory) + len(optional))
        drafts.append(
            [rec, notes, mandatory, optional, min(max(want, low, MIN_CLAIMS), high), low, high]
        )

    target = [d[4] for d in drafts]
    while sum(target) != total_claims:
        step = 1 if sum(target) < total_claims else -1
        movable = [i for i, d in enumerate(drafts) if d[5] <= target[i] + step <= d[6]]
        if not movable:
            raise RuntimeError("cannot reach the requested claim total")
        target[rng.choice(movable)] += step

    contexts: list[EncounterContext] = []
    structures = []
    for d, t in zip(drafts, target, strict=True):
        rec, notes, mandatory, optional = d[0], d[1], d[2], d[3]
        chosen = mandatory + rng.sample(optional, t - len(mandatory))
        sentences = arrange(rng, chosen)
        for k, unit in enumerate((u for s in sentences for u in s), start=1):
            unit.id = f"u{k:02d}"
        contexts.append(EncounterContext(rec, notes, [u for s in sentences for u in s]))
        structures.append(sentences)

    plan_dataset(rng, contexts)

    encounters = []
    for index, (ctx, sentences) in enumerate(zip(contexts, structures, strict=True), start=1):
        ref = [[RefUnit(id=u.id, kind=u.kind, text=u.text) for u in s] for s in sentences]
        reference_text, _ = compose_summary(ref)
        draft_text, draft_units = compose_summary(
            ref,
            {p.unit_id: p.replacement for p in ctx.plan},
            {p.unit_id: p.type for p in ctx.plan},
        )
        encounters.append(
            Encounter(
                id=ctx.rec.id,
                split="dev" if index <= DEV_ENCOUNTERS else "test",
                notes=ctx.notes,
                sentences=ref,
                plan=ctx.plan,
                reference_text=reference_text,
                draft_text=draft_text,
                draft_units=draft_units,
            )
        )
    return Dataset(seed=seed, encounters=encounters)
