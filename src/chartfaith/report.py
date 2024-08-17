"""Markdown and self-contained HTML reports for one checked encounter."""

from __future__ import annotations

from collections import Counter

from jinja2 import Environment, PackageLoader, select_autoescape

from chartfaith.schemas import Notes
from chartfaith.verify import CONTRADICTED, SUPPORTED, UNSUPPORTED, UNVERIFIABLE, ClaimResult

_env = Environment(
    loader=PackageLoader("chartfaith", "templates"),
    autoescape=select_autoescape(["html", "j2"]),
    trim_blocks=True,
    lstrip_blocks=True,
)


def _counts(results: list[ClaimResult]) -> dict[str, int]:
    c = Counter(r.verdict for r in results)
    return {
        "total": len(results),
        "supported": c[SUPPORTED],
        "contradicted": c[CONTRADICTED],
        "unsupported": c[UNSUPPORTED],
        "unverifiable": c[UNVERIFIABLE],
    }


def _segments(summary: str, results: list[ClaimResult]) -> list[dict]:
    segments: list[dict] = []
    pos = 0
    for r in results:
        if r.claim.start > pos:
            segments.append({"text": summary[pos : r.claim.start], "verdict": None, "label": ""})
        segments.append(
            {"text": summary[r.claim.start : r.claim.end], "verdict": r.verdict, "label": r.label}
        )
        pos = r.claim.end
    if pos < len(summary):
        segments.append({"text": summary[pos:], "verdict": None, "label": ""})
    return segments


def render_html(notes: Notes, summary: str, results: list[ClaimResult]) -> str:
    return _env.get_template("encounter.html.j2").render(
        title=notes.encounter_id,
        counts=_counts(results),
        segments=_segments(summary, results),
        results=results,
        sentence_text={s.id: s.text for s in notes.sentences},
    )


def render_markdown(notes: Notes, summary: str, results: list[ClaimResult]) -> str:
    texts = {s.id: s.text for s in notes.sentences}
    c = _counts(results)
    lines = [
        f"# chartfaith report: {notes.encounter_id}",
        "",
        f"{c['total']} claims: {c['supported']} supported, {c['contradicted']} contradicted, "
        f"{c['unsupported']} unsupported, {c['unverifiable']} unverifiable.",
        "",
        "| # | Claim | Verdict | Why | Evidence |",
        "|---|-------|---------|-----|----------|",
    ]
    for r in results:
        verdict = r.label + (" (model_judged)" if r.model_judged else "")
        evidence = "<br>".join(f"`{i}` {texts[i]}" for i in r.evidence_ids)
        cells = [r.claim.id, r.claim.text, verdict, r.detail, evidence]
        lines.append("| " + " | ".join(x.replace("|", "\\|") for x in cells) + " |")
    return "\n".join(lines) + "\n"
