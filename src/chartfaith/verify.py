"""Claim-level verdicts from comparing typed slots against aligned evidence sentences.

A claim is SUPPORTED when every slot it carries is matched in the evidence, CONTRADICTED(reason)
when the same entity appears with a different dose, frequency, laterality, polarity, date or lab
value, and UNSUPPORTED when an entity it names appears nowhere in the notes. Claims with no
typed slot go to the model judge and are marked `model_judged`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

from chartfaith.align import BM25, Alignment, align_claim, tokenize
from chartfaith.claims import Claim, split_claims
from chartfaith.model import FakeJudge, Judge
from chartfaith.normalize import frequencies_agree
from chartfaith.schemas import Notes
from chartfaith.slots import (
    AllergyMention,
    DateMention,
    FindingMention,
    LabMention,
    MedMention,
    SiteMention,
    Slots,
    extract_slots,
)

SUPPORTED = "SUPPORTED"
CONTRADICTED = "CONTRADICTED"
UNSUPPORTED = "UNSUPPORTED"
UNVERIFIABLE = "UNVERIFIABLE"
REASONS = ("dose", "frequency", "laterality", "negation", "value", "date")
MAX_CITED = 3


@dataclass
class ClaimResult:
    claim: Claim
    verdict: str
    reason: str | None = None
    entity: str | None = None
    claim_value: str | None = None
    source_value: str | None = None
    evidence_ids: list[str] = field(default_factory=list)
    model_judged: bool = False
    detail: str = ""

    @property
    def label(self) -> str:
        return f"{self.verdict}({self.reason})" if self.reason else self.verdict

    @property
    def flagged(self) -> bool:
        return self.verdict in (CONTRADICTED, UNSUPPORTED)

    def to_dict(self) -> dict:
        return {
            "claim_id": self.claim.id,
            "text": self.claim.text,
            "start": self.claim.start,
            "end": self.claim.end,
            "verdict": self.verdict,
            "reason": self.reason,
            "entity": self.entity,
            "claim_value": self.claim_value,
            "source_value": self.source_value,
            "evidence_ids": self.evidence_ids,
            "model_judged": self.model_judged,
            "detail": self.detail,
        }


@dataclass
class _Check:
    status: str  # match | contradict | missing | skip
    reason: str | None = None
    entity: str | None = None
    claim_value: str | None = None
    source_value: str | None = None
    evidence: list[str] = field(default_factory=list)
    detail: str = ""


class NotesIndex:
    """Notes sentences with their slots, entity keys and a BM25 index, built once per encounter."""

    def __init__(self, notes: Notes) -> None:
        self.notes = notes
        self.anchors = notes.to_anchors()
        self.ids = [s.id for s in notes.sentences]
        self.texts = [s.text for s in notes.sentences]
        self.slots: list[Slots] = [extract_slots(t) for t in self.texts]
        self.keys = [s.entity_keys() for s in self.slots]
        self.primary = [s.primary_keys() for s in self.slots]
        self.bm25 = BM25([tokenize(t) for t in self.texts])
        self.position = {sid: i for i, sid in enumerate(self.ids)}

    def text_of(self, sentence_id: str) -> str:
        return self.texts[self.position[sentence_id]]


class Verifier:
    def __init__(self, judge: Judge | None = None, top_k: int = 5) -> None:
        self.judge = judge or FakeJudge()
        self.top_k = top_k

    def check(self, notes: Notes, summary: str) -> list[ClaimResult]:
        index = NotesIndex(notes)
        return [self.check_claim(index, c) for c in split_claims(summary)]

    # ------------------------------------------------------------------ one claim

    def check_claim(self, index: NotesIndex, claim: Claim) -> ClaimResult:
        slots = extract_slots(claim.text)
        top = align_claim(
            claim.text, slots.entity_keys(), index.bm25, index.ids, index.keys, self.top_k
        )
        top_ids = [a.sentence_id for a in top]
        if not slots.has_any:
            return self._judged(index, claim, top_ids)

        checks: list[_Check] = []
        checks += [self._check_med(index, top_ids, m) for m in slots.meds]
        checks += [self._check_procedure(index, top_ids, p.procedure) for p in slots.procedures]
        checks += [self._check_site(index, top_ids, s) for s in slots.sites]
        checks += [self._check_finding(index, top_ids, f) for f in slots.findings]
        checks += [self._check_lab(index, top_ids, x) for x in slots.labs]
        checks += [self._check_allergy(index, a) for a in slots.allergies]
        checks += [self._check_date(index, slots, d) for d in slots.dates]

        contradictions = [c for c in checks if c.status == "contradict"]
        if contradictions:
            first = min(contradictions, key=lambda c: REASONS.index(c.reason or "date"))
            return ClaimResult(
                claim,
                CONTRADICTED,
                first.reason,
                first.entity,
                first.claim_value,
                first.source_value,
                first.evidence,
                detail=first.detail,
            )
        missing = [c for c in checks if c.status == "missing"]
        if missing:
            first = missing[0]
            nearest = top_ids[:2]
            return ClaimResult(
                claim,
                UNSUPPORTED,
                None,
                first.entity,
                first.claim_value,
                None,
                nearest,
                detail=first.detail,
            )
        matches = [c for c in checks if c.status == "match"]
        if matches:
            ids = list(dict.fromkeys(i for c in matches for i in c.evidence))[:MAX_CITED]
            return ClaimResult(claim, SUPPORTED, evidence_ids=ids, detail="all slots matched")
        return self._judged(index, claim, top_ids)

    def _judged(self, index: NotesIndex, claim: Claim, top_ids: list[str]) -> ClaimResult:
        evidence = [index.text_of(i) for i in top_ids]
        result = self.judge.judge(claim.text, evidence)
        i = result.evidence_index
        cited = top_ids[i : i + 1] if i is not None else []
        return ClaimResult(
            claim,
            result.verdict,
            evidence_ids=cited or top_ids[:2],
            model_judged=True,
            detail=result.rationale or "no typed slot; judged by the model",
        )

    # --------------------------------------------------------------- slot checks

    @staticmethod
    def _candidates(index: NotesIndex, key: str, top_ids: list[str]) -> list[int]:
        """Sentences carrying `key`: among the top-ranked ones, else anywhere in the notes."""
        everywhere = [i for i, keys in enumerate(index.keys) if key in keys]
        in_top = [i for i in everywhere if index.ids[i] in top_ids]
        return in_top or everywhere

    @staticmethod
    def _ids(index: NotesIndex, indices: list[int]) -> list[str]:
        return list(dict.fromkeys(index.ids[i] for i in indices))[:MAX_CITED]

    def _check_med(self, index: NotesIndex, top_ids: list[str], m: MedMention) -> _Check:
        key = f"med:{m.drug}"
        cand = self._candidates(index, key, top_ids)
        if not cand:
            return _Check(
                "missing", entity=key, claim_value=m.drug, detail=f"{m.drug} not in notes"
            )
        # A discharge summary describes the discharge regimen, so when the chart has a
        # discharge-section sentence for this drug, it outranks admission and home-med lists.
        discharge = [
            i
            for i, keys in enumerate(index.keys)
            if key in keys and "discharge" in index.notes.sentences[i].section.lower()
        ]
        evidence = [
            (i, x) for i in (discharge or cand) for x in index.slots[i].meds if x.drug == m.drug
        ]
        if m.dose is not None:
            dosed = [(i, x) for i, x in evidence if x.dose is not None]
            if dosed:
                agreeing = [(i, x) for i, x in dosed if x.dose == m.dose]
                if not agreeing:
                    return _Check(
                        "contradict",
                        "dose",
                        key,
                        str(m.dose),
                        str(dosed[0][1].dose),
                        self._ids(index, [i for i, _ in dosed]),
                        f"{m.drug}: claim says {m.dose}, notes say {dosed[0][1].dose}",
                    )
                evidence = agreeing
        if m.freq is not None:
            timed = [(i, x) for i, x in evidence if x.freq is not None]
            if timed:
                agreeing = [(i, x) for i, x in timed if frequencies_agree(m.freq, x.freq)]
                if not agreeing:
                    return _Check(
                        "contradict",
                        "frequency",
                        key,
                        str(m.freq),
                        str(timed[0][1].freq),
                        self._ids(index, [i for i, _ in timed]),
                        f"{m.drug}: claim says {m.freq}, notes say {timed[0][1].freq}",
                    )
                evidence = agreeing
        return _Check("match", entity=key, evidence=self._ids(index, [i for i, _ in evidence]))

    def _check_procedure(self, index: NotesIndex, top_ids: list[str], name: str) -> _Check:
        key = f"proc:{name}"
        cand = self._candidates(index, key, top_ids)
        if not cand:
            return _Check("missing", entity=key, claim_value=name, detail=f"{name} not in notes")
        return _Check("match", entity=key, evidence=self._ids(index, cand))

    def _check_site(self, index: NotesIndex, top_ids: list[str], s: SiteMention) -> _Check:
        key = f"site:{s.site}"
        cand = self._candidates(index, key, top_ids)
        if not cand:
            if s.implied:  # the procedure check already reports the missing entity
                return _Check("skip")
            return _Check(
                "missing", entity=key, claim_value=s.site, detail=f"{s.site} not in notes"
            )
        if s.laterality is None:
            return _Check("match", entity=key, evidence=self._ids(index, cand))
        sided = [
            (i, x) for i in cand for x in index.slots[i].sites if x.site == s.site and x.laterality
        ]
        if not sided:
            return _Check("match", entity=key, evidence=self._ids(index, cand))
        agreeing = [(i, x) for i, x in sided if x.laterality == s.laterality]
        if agreeing:
            return _Check("match", entity=key, evidence=self._ids(index, [i for i, _ in agreeing]))
        return _Check(
            "contradict",
            "laterality",
            key,
            s.laterality,
            sided[0][1].laterality,
            self._ids(index, [i for i, _ in sided]),
            f"{s.site}: claim says {s.laterality}, notes say {sided[0][1].laterality}",
        )

    def _check_finding(self, index: NotesIndex, top_ids: list[str], f: FindingMention) -> _Check:
        key = f"finding:{f.concept}"
        cand = self._candidates(index, key, top_ids)
        if not cand:
            return _Check(
                "missing", entity=key, claim_value=f.concept, detail=f"{f.concept} not in notes"
            )
        evidence = [(i, x) for i in cand for x in index.slots[i].findings if x.concept == f.concept]
        agreeing = [(i, x) for i, x in evidence if x.negated == f.negated]
        if agreeing:
            return _Check("match", entity=key, evidence=self._ids(index, [i for i, _ in agreeing]))
        word = {True: "negated", False: "affirmed"}
        return _Check(
            "contradict",
            "negation",
            key,
            word[f.negated],
            word[evidence[0][1].negated],
            self._ids(index, [i for i, _ in evidence]),
            f"{f.concept}: claim {word[f.negated]}, notes {word[evidence[0][1].negated]}",
        )

    def _check_lab(self, index: NotesIndex, top_ids: list[str], x: LabMention) -> _Check:
        key = f"lab:{x.lab}"
        cand = self._candidates(index, key, top_ids)
        if not cand:
            return _Check("missing", entity=key, claim_value=x.lab, detail=f"{x.lab} not in notes")
        valued = [
            (i, y)
            for i in cand
            for y in index.slots[i].labs
            if y.lab == x.lab and y.value is not None
        ]
        if x.value is None or not valued:
            return _Check("match", entity=key, evidence=self._ids(index, cand))
        agreeing = [
            (i, y)
            for i, y in valued
            if y.value == x.value and (x.unit is None or y.unit is None or x.unit == y.unit)
        ]
        if agreeing:
            return _Check("match", entity=key, evidence=self._ids(index, [i for i, _ in agreeing]))
        return _Check(
            "contradict",
            "value",
            key,
            f"{x.value} {x.unit or ''}".strip(),
            f"{valued[0][1].value} {valued[0][1].unit or ''}".strip(),
            self._ids(index, [i for i, _ in valued]),
            f"{x.lab}: claim says {x.value}, notes say {valued[0][1].value}",
        )

    def _check_allergy(self, index: NotesIndex, a: AllergyMention) -> _Check:
        key = f"allergy:{a.allergen or 'none'}"
        sentences = [(i, m) for i, s in enumerate(index.slots) for m in s.allergies if s.allergies]
        none_ev = [(i, m) for i, m in sentences if m.allergen is None]
        named_ev = [(i, m) for i, m in sentences if m.allergen is not None]
        if a.allergen is None:
            if none_ev:
                return _Check(
                    "match", entity=key, evidence=self._ids(index, [i for i, _ in none_ev])
                )
            if named_ev:
                return self._allergy_conflict(index, key, "no known allergies", named_ev)
            return _Check("skip")
        if any(m.allergen == a.allergen for _, m in named_ev):
            hits = [i for i, m in named_ev if m.allergen == a.allergen]
            return _Check("match", entity=key, evidence=self._ids(index, hits))
        if none_ev:
            return self._allergy_conflict(index, key, f"allergic to {a.allergen}", none_ev)
        return _Check(
            "missing",
            entity=key,
            claim_value=a.allergen,
            detail=f"{a.allergen} allergy not in notes",
        )

    def _allergy_conflict(
        self,
        index: NotesIndex,
        key: str,
        claim_value: str,
        evidence: list[tuple[int, AllergyMention]],
    ) -> _Check:
        source = (
            "no known allergies"
            if evidence[0][1].allergen is None
            else "allergic to " + ", ".join(sorted({m.allergen or "" for _, m in evidence}))
        )
        source_key = f"allergy:{evidence[0][1].allergen or 'none'}"  # the entity the notes hold
        return _Check(
            "contradict",
            "negation",
            source_key,
            claim_value,
            source,
            self._ids(index, [i for i, _ in evidence]),
            f"allergies: claim says {claim_value}, notes say {source}",
        )

    def _check_date(self, index: NotesIndex, slots: Slots, d: DateMention) -> _Check:
        value = d.resolve(index.anchors)
        if value is None:
            return _Check("skip")
        primary = slots.primary_keys()
        scoped = [i for i, keys in enumerate(index.primary) if primary & keys]
        everywhere = list(range(len(index.ids)))

        def pool(indices: list[int], event: str | None) -> dict[date, list[str]]:
            found: dict[date, list[str]] = {}
            for i in indices:
                for nd in index.slots[i].dates:
                    resolved = nd.resolve(index.anchors)
                    if resolved is not None and (event is None or nd.event == event):
                        found.setdefault(resolved, []).append(index.ids[i])
            return found

        if d.event != "other":
            entity = f"date:{d.event}"
            local = pool(scoped, d.event)
            wide = pool(everywhere, d.event)
            if not local:
                local = wide
            candidates = [local, wide]
        else:
            local = pool(scoped, None)
            candidates = [local]
            first_sentence = next(iter(next(iter(local.values()), [])), None)
            shared = (
                sorted(primary & index.primary[index.position[first_sentence]]) if local else []
            )
            entity = shared[0] if shared else "date:other"
        if not local:
            return _Check("skip")
        for found in candidates:
            if value in found:
                return _Check("match", entity=entity, evidence=list(dict.fromkeys(found[value])))
        source = sorted(local)
        cited = list(dict.fromkeys(i for v in source for i in local[v]))[:MAX_CITED]
        source_text = ", ".join(v.isoformat() for v in source)
        return _Check(
            "contradict",
            "date",
            entity,
            value.isoformat(),
            ", ".join(v.isoformat() for v in source),
            cited,
            f"date: claim says {value.isoformat()}, notes say {source_text}",
        )


__all__ = [
    "CONTRADICTED",
    "SUPPORTED",
    "UNSUPPORTED",
    "UNVERIFIABLE",
    "Alignment",
    "ClaimResult",
    "NotesIndex",
    "Verifier",
]
