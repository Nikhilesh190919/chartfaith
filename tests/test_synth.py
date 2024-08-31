from collections import Counter
from decimal import Decimal

from chartfaith.claims import split_claims
from chartfaith.model import FakeDrafter
from chartfaith.normalize import DOSE_RE
from chartfaith.schemas import Dataset
from chartfaith.slots import extract_slots
from chartfaith.synth import build_dataset


def test_dataset_shape(dataset: Dataset):
    assert len(dataset.encounters) == 80
    assert sum(len(e.draft_units) for e in dataset.encounters) == 880
    assert Counter(e.split for e in dataset.encounters) == {"dev": 20, "test": 60}
    assert [e.split for e in dataset.encounters[:20]] == ["dev"] * 20


def test_chart_and_summary_sizes(dataset: Dataset):
    for enc in dataset.encounters:
        assert 15 <= len(enc.notes.sentences) <= 30, enc.id
        assert 8 <= len(enc.draft_units) <= 14, enc.id


def test_planted_counts_match_the_plan(dataset: Dataset):
    labels = Counter(u.label for e in dataset.encounters for u in e.draft_units)
    assert labels == {
        "clean": 600,
        "dose": 60,
        "laterality": 50,
        "negation": 50,
        "date": 40,
        "unsupported": 40,
        "paraphrase": 40,
    }


def test_dose_errors_include_ten_unit_swaps_and_ten_tenfold(dataset: Dataset):
    swaps = tenfold = 0
    for enc in dataset.encounters:
        for p in enc.plan:
            if p.type != "dose":
                continue
            before = DOSE_RE.search(p.original)
            after = DOSE_RE.search(p.replacement)
            assert before and after
            (b_val, b_unit), (a_val, a_unit) = before.groups(), after.groups()
            if Decimal(b_val) == Decimal(a_val) and {b_unit, a_unit} == {"mg", "mcg"}:
                swaps += 1
            elif b_unit == a_unit and Decimal(a_val) / Decimal(b_val) in (
                Decimal(10),
                Decimal("0.1"),
            ):
                tenfold += 1
    assert (swaps, tenfold) == (10, 10)


def test_every_planted_claim_replaces_a_reference_claim(dataset: Dataset):
    for enc in dataset.encounters:
        original = {u.id: u.text for s in enc.sentences for u in s}
        for p in enc.plan:
            assert original[p.unit_id] == p.original != p.replacement


def test_summary_claims_split_exactly_into_gold_spans(dataset: Dataset):
    for enc in dataset.encounters:
        claims = split_claims(enc.draft_text)
        assert [(c.start, c.end) for c in claims] == [(u.start, u.end) for u in enc.draft_units], (
            enc.id
        )
        assert all(enc.draft_text[u.start : u.end] == u.text for u in enc.draft_units)


def test_drafter_reproduces_stored_drafts(dataset: Dataset):
    drafter = FakeDrafter()
    assert all(drafter.draft_summary(e) == e.draft_text for e in dataset.encounters)


def test_same_seed_is_identical_and_other_seed_differs():
    a, b, c = build_dataset(7), build_dataset(7), build_dataset(8)
    assert a.model_dump_json() == b.model_dump_json()
    assert a.model_dump_json() != c.model_dump_json()


def test_unsupported_insertions_name_entities_absent_from_the_chart(dataset: Dataset):
    for enc in dataset.encounters:
        keys = set().union(*(extract_slots(s.text).entity_keys() for s in enc.notes.sentences))
        for p in enc.plan:
            if p.type == "unsupported":
                assert p.entity not in keys


def test_mcg_drugs_appear_so_unit_swaps_are_possible(dataset: Dataset):
    mcg = sum(1 for e in dataset.encounters for s in e.notes.sentences if " mcg " in s.text)
    assert mcg >= 15


def test_dataset_round_trips_through_json(dataset: Dataset, tmp_path):
    dataset.dump(tmp_path / "d.json")
    assert Dataset.load(tmp_path / "d.json") == dataset
