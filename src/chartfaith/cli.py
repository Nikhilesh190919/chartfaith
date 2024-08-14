"""Command line: `chartfaith seed`, `chartfaith check` and `chartfaith eval`."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from chartfaith.evaluate import dumps, evaluate, evaluate_heldout
from chartfaith.model import FakeJudge, Judge, ModelConfigError, OpenAICompatModel
from chartfaith.report import render_html, render_markdown
from chartfaith.schemas import ERROR_TYPES, Dataset, Notes
from chartfaith.synth import build_dataset
from chartfaith.verify import Verifier

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
console = Console(width=110)

STYLE = {
    "SUPPORTED": "green",
    "CONTRADICTED": "red",
    "UNSUPPORTED": "yellow",
    "UNVERIFIABLE": "cyan",
}


def _judge(name: str) -> Judge:
    if name == "fake":
        return FakeJudge()
    if name == "openai":
        try:
            return OpenAICompatModel.from_env()
        except ModelConfigError as exc:
            raise typer.BadParameter(str(exc)) from exc
    raise typer.BadParameter("judge must be 'fake' or 'openai'")


@app.command()
def seed(
    seed: Annotated[int, typer.Option(help="Seed for the synthetic encounters.")] = 7,
    out: Annotated[Path, typer.Option(help="Directory to write the dataset to.")] = Path("data"),
) -> None:
    """Write 80 synthetic encounters: notes, reference summaries and drafted summaries."""
    ds = build_dataset(seed)
    for sub in ("notes", "reference", "summaries"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    ds.dump(out / "dataset.json")
    for enc in ds.encounters:
        (out / "notes" / f"{enc.id}.json").write_text(
            json.dumps(enc.notes.model_dump(mode="json"), indent=1) + "\n", encoding="utf-8"
        )
        (out / "reference" / f"{enc.id}.txt").write_text(
            enc.reference_text + "\n", encoding="utf-8"
        )
        (out / "summaries" / f"{enc.id}.txt").write_text(enc.draft_text + "\n", encoding="utf-8")
    planted = sum(len(e.plan) for e in ds.encounters)
    claims = sum(len(e.draft_units) for e in ds.encounters)
    console.print(
        f"wrote {len(ds.encounters)} encounters ({claims} claims, {planted} planted) to {out}"
    )


@app.command()
def check(
    notes: Annotated[Path, typer.Option(exists=True, help="Encounter notes JSON.")],
    summary: Annotated[Path, typer.Option(exists=True, help="Drafted summary text file.")],
    judge: Annotated[
        str, typer.Option(help="Judge for claims with no typed slot: fake or openai.")
    ] = "fake",
    as_json: Annotated[bool, typer.Option("--json", help="Print results as JSON.")] = False,
    html: Annotated[
        Path | None, typer.Option(help="Also write a self-contained HTML report.")
    ] = None,
    md: Annotated[Path | None, typer.Option(help="Also write a Markdown report.")] = None,
) -> None:
    """Check each claim of a summary against the encounter notes."""
    chart = Notes.load(notes)
    text = summary.read_text(encoding="utf-8").strip()
    results = Verifier(_judge(judge)).check(chart, text)
    if html:
        html.write_text(render_html(chart, text, results), encoding="utf-8")
    if md:
        md.write_text(render_markdown(chart, text, results), encoding="utf-8")
    if as_json:
        typer.echo(json.dumps([r.to_dict() for r in results], indent=2))
        return
    table = Table(show_lines=False)
    for column in ("#", "Claim", "Verdict", "Evidence"):
        table.add_column(column, overflow="fold")
    for r in results:
        style = STYLE[r.verdict]
        label = r.label + (" [model_judged]" if r.model_judged else "")
        table.add_row(
            r.claim.id, r.claim.text, f"[{style}]{label}[/{style}]", ", ".join(r.evidence_ids)
        )
    console.print(table)
    texts = {s.id: s.text for s in chart.sentences}
    for r in results:
        if r.flagged:
            console.print(f"[bold]{r.claim.id}[/bold] {r.label}: {r.detail}")
            for sid in r.evidence_ids:
                console.print(f"    {sid}: {texts[sid]}")


@app.command("eval")
def eval_command(
    seed: Annotated[int, typer.Option(help="Seed used when --data is not given.")] = 7,
    data: Annotated[
        Path | None, typer.Option(help="Dataset directory written by `chartfaith seed`.")
    ] = None,
    out: Annotated[
        Path, typer.Option(help="Directory for report.json and per-encounter reports.")
    ] = Path("out"),
    encounter_reports: Annotated[
        bool, typer.Option(help="Write an HTML and Markdown report per encounter.")
    ] = True,
) -> None:
    """Measure recall per planted error type, false alarms and the similarity baseline."""
    ds = Dataset.load(data / "dataset.json") if data else build_dataset(seed)
    ev = evaluate(ds)
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(dumps(ev.report), encoding="utf-8")
    if encounter_reports:
        (out / "html").mkdir(exist_ok=True)
        (out / "md").mkdir(exist_ok=True)
        for enc in ds.encounters:
            results = ev.results[enc.id]
            (out / "html" / f"{enc.id}.html").write_text(
                render_html(enc.notes, enc.draft_text, results), encoding="utf-8"
            )
            (out / "md" / f"{enc.id}.md").write_text(
                render_markdown(enc.notes, enc.draft_text, results), encoding="utf-8"
            )
    _print_report(ev.report)
    console.print(f"report written to {out / 'report.json'}")


@app.command()
def heldout(
    fixture: Annotated[
        Path, typer.Option(exists=True, help="Held-out claims fixture (JSON).")
    ] = Path("examples/heldout.json"),
) -> None:
    """Score the verifier on hand-written claims in wording the generator never emits."""
    report = evaluate_heldout(fixture)
    table = Table(title=f"Held-out wording ({report['claims']} claims)")
    for column in ("type", "n", "recall [Wilson 95%]"):
        table.add_column(column)
    for t in ERROR_TYPES:
        cell = report["recall"][t]
        table.add_row(t, str(cell["n"]), _pct(cell))
    cell = report["recall_all_errors"]
    table.add_row("all errors", str(cell["n"]), _pct(cell))
    cell = report["false_alarm"]
    table.add_row("false alarm on correct claims", str(cell["n"]), _pct(cell))
    console.print(table)
    for miss in report["missed"]:
        console.print(f"missed {miss['label']}: {miss['claim']} -> {miss['verdict']}")
    for alarm in report["false_alarms"]:
        console.print(f"false alarm: {alarm['claim']} -> {alarm['verdict']} ({alarm['detail']})")


def _pct(cell: dict) -> str:
    return f"{cell['rate']:.3f} [{cell['wilson_low']:.3f}, {cell['wilson_high']:.3f}]"


def _print_report(report: dict) -> None:
    verifier, baseline = report["verifier"], report["baseline"]
    all_rows = verifier["all"]
    table = Table(title=f"Recall per planted error type (seed {report['seed']}, all encounters)")
    for column in ("type", "planted n", "verifier recall [Wilson 95%]"):
        table.add_column(column)
    for t in ERROR_TYPES:
        cell = all_rows["recall"][t]
        table.add_row(t, str(cell["n"]), _pct(cell))
    console.print(table)

    test = Table(title="Test split: verifier vs similarity baseline")
    for column in ("type", "n", "verifier recall", "baseline recall"):
        test.add_column(column)
    for t in ERROR_TYPES:
        v, b = verifier["test"]["recall"][t], baseline["test"]["recall"][t]
        test.add_row(t, str(v["n"]), _pct(v), _pct(b))
    console.print(test)

    far = Table(title="False-alarm rate")
    for column in ("claims", "verifier (all)", "verifier (test)", "baseline (test)"):
        far.add_column(column)
    far.add_row(
        "clean",
        _pct(all_rows["false_alarm_clean"]),
        _pct(verifier["test"]["false_alarm_clean"]),
        _pct(baseline["test"]["false_alarm_clean"]),
    )
    paraphrase = all_rows["paraphrase_supported"]
    far.add_row(
        "paraphrase hard negatives",
        f"{paraphrase['n'] - paraphrase['k']}/{paraphrase['n']} flagged",
        "",
        _pct(baseline["test"]["false_alarm_paraphrase"]),
    )
    console.print(far)
    console.print(
        f"baseline threshold {baseline['threshold']} (dev F1 {baseline['dev_f1']}); "
        f"reason accuracy {all_rows['reason_accuracy']['rate']:.3f}; "
        f"model_judged claims {all_rows['model_judged']}"
    )


if __name__ == "__main__":
    app()
