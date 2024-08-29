from datetime import date
from fractions import Fraction

from chartfaith.normalize import (
    Anchors,
    Dose,
    find_dates,
    frequencies_agree,
    parse_frequency,
    resolve_date,
)


def test_one_gram_equals_thousand_mg():
    assert Dose.parse("1 g") == Dose.parse("1000 mg")
    assert Dose.parse("0.5 g") == Dose.parse("500 mg")


def test_mcg_is_not_mg():
    assert Dose.parse("500 mcg") != Dose.parse("500 mg")
    assert Dose.parse("500 mcg") == Dose.parse("0.5 mg")


def test_dose_dimensions_do_not_mix():
    assert Dose.parse("40 units") != Dose.parse("40 mg")
    assert Dose.parse("20 mEq") != Dose.parse("20 mg")


def test_lab_units_are_not_doses():
    assert Dose.parse("creatinine 1.4 mg/dL") is None
    assert Dose.parse("take 12.5 mg daily") == Dose.parse("12.5 mg")


def test_bid_equals_twice_daily():
    a, b = parse_frequency("BID"), parse_frequency("twice daily")
    assert a is not None and b is not None
    assert a.per_day == b.per_day == Fraction(2)
    assert frequencies_agree(a, b)


def test_q8h_equals_tid():
    a, b = parse_frequency("q8h"), parse_frequency("TID")
    assert a == b and a.per_day == Fraction(3)


def test_frequency_forms_and_prn():
    assert parse_frequency("q12h").per_day == Fraction(2)
    assert parse_frequency("QID").per_day == parse_frequency("q6h").per_day == Fraction(4)
    assert parse_frequency("once daily").per_day == Fraction(1)
    prn = parse_frequency("q6h PRN")
    assert prn.prn and prn.per_day == Fraction(4)
    assert not frequencies_agree(prn, parse_frequency("q6h"))
    assert parse_frequency("with meals") is None


def test_post_op_day_two_resolves_from_surgery_date():
    anchors = Anchors(surgery=date(2025, 3, 10), admission=date(2025, 3, 8))
    (raw,) = find_dates("Wound clean on post-op day 2")
    assert resolve_date(raw, anchors) == date(2025, 3, 12)


def test_hospital_day_one_is_admission_day():
    anchors = Anchors(admission=date(2025, 3, 8))
    (raw,) = find_dates("HD#3: afebrile")
    assert resolve_date(raw, anchors) == date(2025, 3, 10)


def test_relative_date_without_anchor_is_unresolved():
    (raw,) = find_dates("POD 2")
    assert resolve_date(raw, Anchors(admission=date(2025, 3, 8))) is None


def test_absolute_date_formats_agree():
    forms = ["2025-03-08", "03/08/2025", "March 8, 2025", "Mar 8 2025", "8 March 2025"]
    for text in forms:
        (raw,) = find_dates(f"Admitted {text}.")
        assert raw.iso == date(2025, 3, 8), text


def test_impossible_date_is_ignored():
    assert find_dates("seen 2025-13-45") == []


def test_thousands_separator_is_one_number():
    assert Dose.parse("acetaminophen 1,000 mg") == Dose.parse("1000 mg")
    assert Dose.parse("1,000 mg") != Dose.parse("0 mg")
    assert Dose.parse("5,000 units") == Dose.parse("5000 units")
    assert Dose.parse("1,250.5 mg") == Dose.parse("1250.5 mg")
    assert Dose.parse("take 5, 500 mg") == Dose.parse("500 mg")  # a list, not a thousand


def test_spelled_out_units_match_symbols():
    assert Dose.parse("500 milligrams") == Dose.parse("500 mg")
    assert Dose.parse("1 gram") == Dose.parse("1000 mg")
    assert Dose.parse("2 grams") == Dose.parse("2000 mg")
    assert Dose.parse("250 micrograms") == Dose.parse("250 mcg")
    assert Dose.parse("500 micrograms") != Dose.parse("500 milligrams")
    assert Dose.parse("20 milliequivalents") == Dose.parse("20 mEq")
