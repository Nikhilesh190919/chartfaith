from decimal import Decimal
from fractions import Fraction

from chartfaith.lexicon import get_lexicon
from chartfaith.negation import negated_mentions
from chartfaith.slots import extract_slots


def finding(text: str, concept: str):
    return next(f for f in extract_slots(text).findings if f.concept == concept)


def test_lexicon_has_sixty_drugs():
    assert len(get_lexicon().section("drug")) == 60


def test_denies_marks_finding_negated():
    assert finding("Patient denies chest pain.", "chest pain").negated


def test_no_change_is_a_pseudo_negation():
    assert not finding("No change in chest pain since admission.", "chest pain").negated


def test_other_pseudo_negations_keep_finding_affirmed():
    assert not finding("No increase in cough overnight.", "cough").negated
    assert not finding("Not only fever but also cough.", "fever").negated


def test_scope_ends_at_but():
    slots = extract_slots("No fever but reports cough.")
    assert {f.concept: f.negated for f in slots.findings} == {"fever": True, "cough": False}


def test_list_stays_inside_negation_window():
    slots = extract_slots("Denies fever, nausea, or vomiting.")
    assert all(f.negated for f in slots.findings) and len(slots.findings) == 3


def test_window_is_six_tokens():
    near = "No history of recent episodes with cough"  # cough is the 6th word after "no"
    far = "No history of recent episodes seen with cough"
    assert negated_mentions(near, [(near.index("cough"), len(near))]) == [True]
    assert negated_mentions(far, [(far.index("cough"), len(far))]) == [False]


def test_post_trigger_negates_preceding_finding():
    assert finding("Pulmonary embolism was ruled out.", "pulmonary embolism").negated


def test_affirmative_verb_ends_scope():
    slots = extract_slots("No fever, reports nausea.")
    assert {f.concept: f.negated for f in slots.findings} == {"fever": True, "nausea": False}


def test_laterality_abbreviations():
    assert extract_slots("R knee pain").sites[0].laterality == "right"
    assert extract_slots("L hip pain").sites[0].laterality == "left"
    assert extract_slots("right knee").sites[0].laterality == "right"
    assert extract_slots("bilateral knees swollen").sites[0].laterality == "bilateral"
    assert extract_slots("bilat shoulder pain").sites[0].laterality == "bilateral"


def test_laterality_is_not_taken_from_distant_words():
    assert extract_slots("Left the unit after knee exam").sites[0].laterality is None


def test_procedure_term_carries_implied_site_and_side():
    slots = extract_slots("Underwent left TKA.")
    assert slots.procedures[0].procedure == "total knee arthroplasty"
    assert slots.sites[0].site == "knee" and slots.sites[0].laterality == "left"
    assert slots.sites[0].implied


def test_medication_dose_and_frequency():
    slots = extract_slots("Started metformin 500 mg PO BID, lisinopril 10 mg daily.")
    metformin, lisinopril = slots.meds
    assert metformin.drug == "metformin" and metformin.dose.amount == Decimal(500)
    assert metformin.freq.per_day == Fraction(2)
    assert lisinopril.dose.amount == Decimal(10) and lisinopril.freq.per_day == Fraction(1)


def test_dose_before_drug_and_abbreviation():
    slots = extract_slots("Gave 650 mg of APAP q6h PRN.")
    med = slots.meds[0]
    assert med.drug == "acetaminophen" and med.dose.amount == Decimal(650)
    assert med.freq.prn and med.freq.per_day == Fraction(4)


def test_case_sensitive_abbreviation_does_not_match_words():
    slots = extract_slots("The pe was noted; a cap on the bottle; asa")
    assert not slots.findings and not slots.meds


def test_lab_value_and_unit():
    (lab,) = extract_slots("Creatinine was 1.4 mg/dL on admission").labs
    assert lab.lab == "creatinine" and lab.value == Decimal("1.4") and lab.unit == "mg/dl"
    assert extract_slots("Hgb 9.2 g/dL").labs[0].lab == "hemoglobin"
    assert extract_slots("A1c 7.2%").labs[0].value == Decimal("7.2")


def test_allergy_forms():
    assert extract_slots("Allergies: NKDA.").allergies[0].allergen is None
    assert extract_slots("No known drug allergies").allergies[0].allergen is None
    names = [a.allergen for a in extract_slots("Allergic to PCN (rash), sulfa (hives)").allergies]
    assert names == ["penicillin", "sulfa"]


def test_date_event_follows_nearest_cue():
    slots = extract_slots("Admitted 2025-03-08 with CAP; discharged 2025-03-12.")
    assert [d.event for d in slots.dates] == ["admission", "discharge"]
    assert extract_slots("Follow-up with cardiology on 2025-04-02").dates[0].event == "followup"
    assert extract_slots("POD 2: no fever").dates[0].event == "other"


def test_entity_keys_name_what_a_sentence_is_about():
    keys = extract_slots("R TKA on 2025-03-10; started warfarin 5 mg daily").entity_keys()
    assert {"proc:total knee arthroplasty", "site:knee", "med:warfarin", "date:procedure"} <= keys


def test_dose_with_thousands_separator_and_spelled_out_unit_reach_the_slot():
    (a,) = extract_slots("Acetaminophen 1,000 mg q6h").meds
    assert a.dose.amount == Decimal(1000)
    (b,) = extract_slots("Metformin 500 milligrams twice daily").meds
    assert b.dose.amount == Decimal(500) and b.freq.per_day == Fraction(2)
    (c,) = extract_slots("Gave 1,000 milligrams of acetaminophen").meds
    assert c.dose.amount == Decimal(1000)


def test_plural_symptoms_and_diagnoses_match_their_singular_concept():
    assert finding("Denies fevers or chills.", "fever").negated
    assert finding("Recurrent headaches.", "headache").negated is False
    assert finding("Several urinary tract infections.", "urinary tract infection")
    assert finding("Reports coughs.", "cough")


def test_excluded_is_a_post_negation_cue():
    assert finding("Pulmonary embolism was excluded by CTA.", "pulmonary embolism").negated
    assert finding("DVT excluded on ultrasound.", "deep vein thrombosis").negated
    assert finding("Pulmonary embolism was present.", "pulmonary embolism").negated is False


def test_sided_laterality_before_the_site():
    assert extract_slots("Right-sided knee pain").sites[0].laterality == "right"
    assert extract_slots("left sided hip pain").sites[0].laterality == "left"


def test_laterality_written_after_the_site():
    assert extract_slots("Pain in the knee, left").sites[0].laterality == "left"
    assert extract_slots("Knee arthroscopy on the left side").sites[0].laterality == "left"
    assert extract_slots("Swelling of the ankle (R)").sites[0].laterality == "right"
    assert extract_slots("Shoulders, bilateral").sites[0].laterality == "bilateral"


def test_trailing_side_that_belongs_to_the_next_site_is_not_borrowed():
    sites = extract_slots("Pain in knee, left hip stiff").sites
    assert [(s.site, s.laterality) for s in sites] == [("knee", None), ("hip", "left")]
    assert extract_slots("Knee pain was left untreated").sites[0].laterality is None
