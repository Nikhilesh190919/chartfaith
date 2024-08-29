import json
from pathlib import Path

from chartfaith.evaluate import Evaluation, dumps, evaluate, evaluate_heldout, wilson
from chartfaith.schemas import Dataset
from chartfaith.slots import extract_slots
from chartfaith.synth import build_dataset
from chartfaith.verify import CONTRADICTED, SUPPORTED


def test_wilson_interval_for_48_of_50():
    lo, hi = wilson(48, 50)
    assert (f"{lo:.4f}", f"{hi:.4f}") == ("0.8654", "0.9890")


def test_wilson_edges():
    assert wilson(0, 0) == (0.0, 0.0)
    lo, hi = wilson(50, 50)
    assert hi == 1.0 or abs(hi - 1.0) < 1e-12
    assert 0.92 < lo < 0.94


def test_recall_thresholds_on_all_encounters(evaluation: Evaluation):
    recall = evaluation.report["verifier"]["all"]["recall"]
    floors = {"dose": 0.95, "laterality": 0.95, "negation": 0.90, "date": 0.90, "unsupported": 0.90}
    for kind, floor in floors.items():
        assert recall[kind]["rate"] >= floor, kind
    assert recall["dose"]["n"] == 60 and recall["unsupported"]["n"] == 40


def test_false_alarm_rate_and_paraphrase_hard_negatives(evaluation: Evaluation):
    verifier = evaluation.report["verifier"]["all"]
    assert verifier["false_alarm_clean"]["n"] == 600
    assert verifier["false_alarm_clean"]["rate"] <= 0.05
    assert verifier["paraphrase_supported"] == {
        **verifier["paraphrase_supported"],
        "k": 40,
        "n": 40,
    }
    paraphrases = [r for r in evaluation.rows if r.label == "paraphrase"]
    assert len(paraphrases) == 40 and all(r.result.verdict == SUPPORTED for r in paraphrases)


def test_reason_matches_planted_type_in_95_percent(evaluation: Evaluation):
    accuracy = evaluation.report["verifier"]["all"]["reason_accuracy"]
    assert accuracy["rate"] >= 0.95 and accuracy["among_contradicted"]["rate"] >= 0.95


def test_every_contradiction_cites_a_sentence_with_the_conflicting_entity(
    dataset: Dataset, evaluation: Evaluation
):
    notes = {e.id: {s.id: s.text for s in e.notes.sentences} for e in dataset.encounters}
    checked = 0
    for row in evaluation.rows:
        r = row.result
        if r.verdict != CONTRADICTED:
            continue
        assert r.evidence_ids and r.entity
        cited = [extract_slots(notes[row.encounter][i]).entity_keys() for i in r.evidence_ids]
        assert any(r.entity in keys for keys in cited), (row.encounter, r.entity, r.evidence_ids)
        checked += 1
    assert checked == 200


def test_baseline_misses_dose_errors_the_verifier_catches(evaluation: Evaluation):
    baseline = evaluation.report["baseline"]["test"]["recall"]["dose"]["rate"]
    verifier = evaluation.report["verifier"]["test"]["recall"]["dose"]["rate"]
    assert baseline <= 0.40
    assert verifier - baseline >= 0.5


def test_baseline_threshold_comes_from_the_dev_split_only(dataset: Dataset):
    ev = evaluate(dataset)
    dev_encounters = {e.id for e in dataset.encounters if e.split == "dev"}
    assert ev.report["baseline"]["dev_claims"] == sum(
        1 for r in ev.rows if r.encounter in dev_encounters
    )
    assert ev.report["baseline"]["test"]["recall"]["dose"]["n"] == sum(
        1 for r in ev.rows if r.label == "dose" and r.encounter not in dev_encounters
    )


def test_unsupported_claims_still_pass_for_the_baseline(evaluation: Evaluation):
    # The cosine baseline can see wholly new content; it is dose, date and laterality it misses.
    base = evaluation.report["baseline"]["test"]["recall"]
    assert base["unsupported"]["rate"] > 0.9
    assert base["date"]["rate"] < 0.3 and base["laterality"]["rate"] < 0.3


def test_model_judged_claims_have_no_typed_slot(evaluation: Evaluation):
    judged = [r for r in evaluation.rows if r.result.model_judged]
    assert len(judged) == evaluation.report["verifier"]["all"]["model_judged"] > 0
    assert all(not extract_slots(r.text).has_any for r in judged)
    assert all(r.label == "clean" for r in judged)


def test_confusion_matrix_is_diagonal_on_seeded_data(evaluation: Evaluation):
    confusion = evaluation.report["verifier"]["all"]["confusion"]
    assert confusion["dose"] == {"CONTRADICTED(dose)": 60}
    assert confusion["unsupported"] == {"UNSUPPORTED": 40}
    assert sum(sum(row.values()) for row in confusion.values()) == 880


def test_same_seed_gives_byte_identical_json_report(dataset: Dataset):
    first = dumps(evaluate(dataset).report)
    second = dumps(evaluate(build_dataset(7)).report)
    assert first == second
    assert json.loads(first)["claims"] == 880


HELDOUT = Path(__file__).resolve().parent.parent / "examples" / "heldout.json"


def test_heldout_result_after_parsing_fixes():
    # First run, before the parsing fixes: 17/23 errors flagged, 2/20 correct claims flagged.
    # The fixture was used once to find those bugs, so this is no longer a clean held-out figure.
    report = evaluate_heldout(HELDOUT)
    assert report["claims"] == 43
    assert {t: (c["k"], c["n"]) for t, c in report["recall"].items()} == {
        "dose": (5, 5),
        "laterality": (3, 3),
        "negation": (4, 5),
        "date": (5, 6),
        "unsupported": (4, 4),
    }
    assert (report["false_alarm"]["k"], report["false_alarm"]["n"]) == (0, 20)
    assert {m["claim"]: m["verdict"] for m in report["missed"]} == {
        "Surgery was performed on the third of June.": "UNVERIFIABLE",
        "Had nausea on post-op day 1.": "SUPPORTED",  # chart says "nausea resolved"; any-match
    }


def test_heldout_fixture_uses_wording_the_generator_never_emits(dataset: Dataset):
    emitted = " ".join(
        e.draft_text + " " + " ".join(s.text for s in e.notes.sentences) for e in dataset.encounters
    )
    for phrase in (
        "milligrams",
        "right-sided",
        "on the left side",
        "was excluded",
        "afebrile",
        "1,000 mg",
        "third of June",
        "c/o",
        "every 6 hours",
    ):
        assert phrase not in emitted, phrase
