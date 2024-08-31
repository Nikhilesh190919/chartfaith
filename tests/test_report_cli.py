import json
from pathlib import Path

from typer.testing import CliRunner

from chartfaith.cli import app
from chartfaith.report import render_html, render_markdown
from chartfaith.schemas import Notes, NoteSentence
from chartfaith.verify import Verifier

EXAMPLES = Path(__file__).resolve().parent.parent / "examples"
runner = CliRunner()


def _checked():
    notes = Notes(
        encounter_id="E-test",
        sentences=[
            NoteSentence(id="s1", text="Home medications: metformin 500 mg PO BID."),
            NoteSentence(id="s2", text="Allergies: NKDA."),
        ],
    )
    summary = (
        "Discharged on metformin 1000 mg BID <script>alert(1)</script>. No known drug allergies."
    )
    return notes, summary, Verifier().check(notes, summary)


def test_html_report_is_self_contained_escaped_and_highlighted():
    notes, summary, results = _checked()
    html = render_html(notes, summary, results)
    assert "<script>alert" not in html and "&lt;script&gt;" in html
    assert 'class="v-CONTRADICTED"' in html and 'class="v-SUPPORTED"' in html
    assert "CONTRADICTED(dose)" in html
    assert "Home medications: metformin 500 mg PO BID." in html
    assert "http://" not in html and "https://" not in html and "<link" not in html


def test_markdown_report_lists_reason_and_evidence_sentence():
    notes, summary, results = _checked()
    md = render_markdown(notes, summary, results)
    assert "| c01 |" in md and "CONTRADICTED(dose)" in md
    assert "`s1` Home medications: metformin 500 mg PO BID." in md


def test_check_command_flags_the_example_summary(tmp_path):
    html, md = tmp_path / "r.html", tmp_path / "r.md"
    result = runner.invoke(
        app,
        [
            "check",
            "--notes",
            str(EXAMPLES / "notes.json"),
            "--summary",
            str(EXAMPLES / "summary.txt"),
            "--html",
            str(html),
            "--md",
            str(md),
        ],
    )
    assert result.exit_code == 0, result.output
    for label in ("CONTRADICTED(laterality)", "CONTRADICTED(negation)", "CONTRADICTED(dose)"):
        assert label in result.output
    assert html.read_text().startswith("<!DOCTYPE html>") and "c08" in md.read_text()


def test_check_json_output_is_machine_readable():
    result = runner.invoke(
        app,
        [
            "check",
            "--notes",
            str(EXAMPLES / "notes.json"),
            "--summary",
            str(EXAMPLES / "summary.txt"),
            "--json",
        ],
    )
    rows = json.loads(result.output)
    assert len(rows) == 12
    assert rows[7]["verdict"] == "CONTRADICTED" and rows[7]["reason"] == "dose"


def test_check_accepts_plain_text_notes(tmp_path):
    notes = tmp_path / "n.json"
    notes.write_text(json.dumps({"text": "Started warfarin 5 mg daily. Denies chest pain."}))
    summary = tmp_path / "s.txt"
    summary.write_text("Started warfarin 10 mg daily.\n")
    result = runner.invoke(
        app, ["check", "--notes", str(notes), "--summary", str(summary), "--json"]
    )
    (row,) = json.loads(result.output)
    assert row["reason"] == "dose" and row["evidence_ids"] == ["s01"]


def test_seed_and_eval_commands_write_files_and_a_repeatable_report(tmp_path):
    data = tmp_path / "data"
    assert runner.invoke(app, ["seed", "--seed", "7", "--out", str(data)]).exit_code == 0
    assert len(list((data / "notes").glob("*.json"))) == 80
    assert len(list((data / "summaries").glob("*.txt"))) == 80
    a, b = tmp_path / "a", tmp_path / "b"
    first = runner.invoke(app, ["eval", "--seed", "7", "--out", str(a)])
    second = runner.invoke(
        app, ["eval", "--data", str(data), "--out", str(b), "--no-encounter-reports"]
    )
    assert first.exit_code == 0 and second.exit_code == 0, first.output + second.output
    assert (a / "report.json").read_bytes() == (b / "report.json").read_bytes()
    assert len(list((a / "html").glob("*.html"))) == 80
    assert "Recall per planted error type" in first.output


def test_heldout_command_prints_table_and_listings():
    result = runner.invoke(app, ["heldout", "--fixture", str(EXAMPLES / "heldout.json")])
    assert result.exit_code == 0, result.output
    assert "Held-out wording (43 claims)" in result.output
    assert "missed date: Surgery was performed on the third of June." in result.output
