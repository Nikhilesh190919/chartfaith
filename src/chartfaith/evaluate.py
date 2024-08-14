"""Score the verifier and the similarity baseline against the planted errors."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from chartfaith.baseline import best_similarity, tune_threshold
from chartfaith.model import Judge
from chartfaith.schemas import ERROR_TYPES, LABELS, Dataset, Notes
from chartfaith.verify import CONTRADICTED, SUPPORTED, UNSUPPORTED, ClaimResult, Verifier

Z95 = 1.959963984540054
REASON_TYPES = ("dose", "laterality", "negation", "date")


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (centre - half, centre + half)


def _rate(k: int, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {
        "k": k,
        "n": n,
        "rate": round(k / n, 4) if n else 0.0,
        "wilson_low": round(lo, 4),
        "wilson_high": round(hi, 4),
    }


@dataclass
class Row:
    encounter: str
    split: str
    label: str  # planted type, "paraphrase" or "clean"
    text: str
    result: ClaimResult
    similarity: float


@dataclass
class Evaluation:
    report: dict
    rows: list[Row]
    results: dict[str, list[ClaimResult]] = field(default_factory=dict)


def evaluate(ds: Dataset, judge: Judge | None = None) -> Evaluation:
    verifier = Verifier(judge)
    rows: list[Row] = []
    results: dict[str, list[ClaimResult]] = {}
    for enc in ds.encounters:
        claims = verifier.check(enc.notes, enc.draft_text)
        results[enc.id] = claims
        sentences = [s.text for s in enc.notes.sentences]
        for result in claims:
            unit = next(u for u in enc.draft_units if u.start <= result.claim.start < u.end)
            rows.append(
                Row(
                    enc.id,
                    enc.split,
                    unit.label,
                    result.claim.text,
                    result,
                    best_similarity(result.claim.text, sentences),
                )
            )

    dev = [r for r in rows if r.split == "dev"]
    threshold = tune_threshold([r.similarity for r in dev], [r.label in ERROR_TYPES for r in dev])
    test = [r for r in rows if r.split == "test"]
    report = {
        "seed": ds.seed,
        "encounters": len(ds.encounters),
        "claims": len(rows),
        "planted": {k: sum(1 for r in rows if r.label == k) for k in LABELS},
        "verifier": {"all": _verifier_metrics(rows), "test": _verifier_metrics(test)},
        "baseline": {
            "threshold": threshold.value,
            "dev_f1": round(threshold.f1, 4),
            "dev_precision": round(threshold.precision, 4),
            "dev_recall": round(threshold.recall, 4),
            "dev_claims": len(dev),
            "test": _baseline_metrics(test, threshold.value),
        },
    }
    return Evaluation(report, rows, results)


def _verifier_metrics(rows: list[Row]) -> dict:
    by = {k: [r for r in rows if r.label == k] for k in LABELS}
    recall = {}
    for t in ERROR_TYPES:
        hits = sum(1 for r in by[t] if r.result.flagged)
        named = sum(1 for r in by[t] if _named_correctly(t, r.result))
        recall[t] = {**_rate(hits, len(by[t])), "named_correctly": named}
    contradicted = [r for t in REASON_TYPES for r in by[t] if r.result.verdict == CONTRADICTED]
    reason_ok = sum(1 for t in REASON_TYPES for r in by[t] if _named_correctly(t, r.result))
    confusion: dict[str, dict[str, int]] = {}
    for r in rows:
        row = confusion.setdefault(r.label, {})
        row[r.result.label] = row.get(r.result.label, 0) + 1
    clean = by["clean"]
    return {
        "recall": recall,
        "false_alarm_clean": _rate(sum(1 for r in clean if r.result.flagged), len(clean)),
        "unverifiable_clean": _rate(
            sum(1 for r in clean if r.result.verdict not in (SUPPORTED, CONTRADICTED, UNSUPPORTED)),
            len(clean),
        ),
        "paraphrase_supported": _rate(
            sum(1 for r in by["paraphrase"] if r.result.verdict == SUPPORTED), len(by["paraphrase"])
        ),
        "reason_accuracy": {
            **_rate(reason_ok, sum(len(by[t]) for t in REASON_TYPES)),
            "among_contradicted": _rate(
                sum(1 for r in contradicted if r.result.reason == r.label), len(contradicted)
            ),
        },
        "model_judged": sum(1 for r in rows if r.result.model_judged),
        "confusion": {k: dict(sorted(v.items())) for k, v in sorted(confusion.items())},
    }


def _named_correctly(label: str, result: ClaimResult) -> bool:
    if label == "unsupported":
        return result.verdict == UNSUPPORTED
    return result.verdict == CONTRADICTED and result.reason == label


def _baseline_metrics(rows: list[Row], threshold: float) -> dict:
    by = {k: [r for r in rows if r.label == k] for k in LABELS}
    flagged = lambda r: r.similarity < threshold  # noqa: E731
    return {
        "recall": {t: _rate(sum(1 for r in by[t] if flagged(r)), len(by[t])) for t in ERROR_TYPES},
        "false_alarm_clean": _rate(sum(1 for r in by["clean"] if flagged(r)), len(by["clean"])),
        "false_alarm_paraphrase": _rate(
            sum(1 for r in by["paraphrase"] if flagged(r)), len(by["paraphrase"])
        ),
    }


def dumps(report: dict) -> str:
    """Canonical JSON: sorted keys, fixed indent, so one seed gives byte-identical output."""
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def evaluate_heldout(path: str | Path, judge: Judge | None = None) -> dict:
    """Score the verifier on hand-written claims in wording the generator never emits.

    The fixture holds charts and single-claim summaries, each labelled with a planted error type
    or "clean"/"paraphrase" (a correct claim). Misses and false alarms are listed in full.
    """
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    verifier = Verifier(judge)
    rows: list[tuple[str, str, ClaimResult]] = []
    for chart in data["charts"]:
        notes = Notes.model_validate(chart["notes"])
        for item in chart["claims"]:
            results = verifier.check(notes, item["text"])
            if len(results) != 1:
                raise ValueError(f"held-out claim must be one claim: {item['text']!r}")
            rows.append((item["label"], item["text"], results[0]))
    correct = [r for r in rows if r[0] in ("clean", "paraphrase")]
    return {
        "claims": len(rows),
        "recall": {
            t: _rate(
                sum(1 for label, _, res in rows if label == t and res.flagged),
                sum(1 for label, _, _ in rows if label == t),
            )
            for t in ERROR_TYPES
        },
        "recall_all_errors": _rate(
            sum(1 for label, _, res in rows if label in ERROR_TYPES and res.flagged),
            sum(1 for label, _, _ in rows if label in ERROR_TYPES),
        ),
        "false_alarm": _rate(sum(1 for _, _, res in correct if res.flagged), len(correct)),
        "missed": [
            {"label": label, "claim": text, "verdict": res.label}
            for label, text, res in rows
            if label in ERROR_TYPES and not res.flagged
        ],
        "false_alarms": [
            {"claim": text, "verdict": res.label, "detail": res.detail}
            for _, text, res in correct
            if res.flagged
        ],
    }
