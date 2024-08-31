import pytest

from chartfaith.schemas import AnchorDates, Notes, NoteSentence
from chartfaith.verify import Verifier

NOTES = Notes(
    encounter_id="t",
    anchors={"admission": "2025-03-08", "surgery": "2025-03-10", "discharge": "2025-03-12"},
    sentences=[
        NoteSentence(id="s1", text="Admission date: 2025-03-08."),
        NoteSentence(
            id="s2", text="Home medications: metformin 500 mg PO BID, lisinopril 10 mg PO daily."
        ),
        NoteSentence(id="s3", text="Allergies: penicillin (rash)."),
        NoteSentence(id="s4", text="L TKA performed on 2025-03-10 under general anesthesia."),
        NoteSentence(id="s5", text="Exam: left knee tenderness and swelling."),
        NoteSentence(id="s6", text="POD 2: no fever; reports nausea."),
        NoteSentence(id="s7", text="Admission labs: Cr 1.4 mg/dL, Hgb 9.2 g/dL."),
        NoteSentence(id="s8", text="Discharge date: 2025-03-12."),
        NoteSentence(id="s9", text="Counseled on low-salt diet and daily weights."),
        NoteSentence(id="s10", text="Patient takes acetaminophen 650 mg q6h PRN."),
    ],
)
assert isinstance(NOTES.anchors, AnchorDates)


def verdict(claim: str):
    (result,) = Verifier().check(NOTES, claim)
    return result


def test_matching_claim_is_supported_and_cites_evidence():
    r = verdict("Discharged on metformin 0.5 g twice daily.")
    assert r.verdict == "SUPPORTED" and r.evidence_ids == ["s2"]


def test_different_dose_is_contradicted_with_source_sentence():
    r = verdict("Discharged on metformin 1000 mg BID.")
    assert (r.verdict, r.reason, r.entity) == ("CONTRADICTED", "dose", "med:metformin")
    assert r.evidence_ids == ["s2"]
    assert (r.claim_value, r.source_value) == ("1000 mg", "500 mg")


def test_unit_swap_is_a_dose_error():
    assert verdict("Started lisinopril 10 mcg daily.").reason == "dose"


def test_frequency_mismatch():
    r = verdict("Continued metformin 500 mg daily.")
    assert (r.verdict, r.reason) == ("CONTRADICTED", "frequency")
    assert verdict("Continued metformin 500 mg q12h.").verdict == "SUPPORTED"


def test_prn_flag_is_part_of_the_frequency():
    assert verdict("Acetaminophen 650 mg q6h PRN.").verdict == "SUPPORTED"
    assert verdict("Acetaminophen 650 mg q6h.").reason == "frequency"


def test_same_site_different_side_is_laterality():
    r = verdict("Underwent right total knee arthroplasty on 2025-03-10.")
    assert (r.verdict, r.reason) == ("CONTRADICTED", "laterality")
    assert set(r.evidence_ids) == {"s4", "s5"}


def test_bilateral_against_left_is_laterality():
    assert verdict("Bilateral knee tenderness.").reason == "laterality"
    assert verdict("L knee tenderness.").verdict == "SUPPORTED"


def test_flipped_polarity_is_negation():
    r = verdict("Reported fever on post-op day 2.")
    assert (r.verdict, r.reason) == ("CONTRADICTED", "negation")
    assert verdict("No nausea.").reason == "negation"
    assert verdict("Reported nausea.").verdict == "SUPPORTED"


def test_no_known_allergies_against_documented_allergy_is_negation():
    r = verdict("No known drug allergies.")
    assert (r.verdict, r.reason) == ("CONTRADICTED", "negation")
    assert r.evidence_ids == ["s3"]
    assert verdict("Allergic to penicillin (rash).").verdict == "SUPPORTED"


def test_wrong_date_is_contradicted_by_event():
    r = verdict("Discharged home on 2025-03-14 in stable condition.")
    assert (r.verdict, r.reason, r.entity) == ("CONTRADICTED", "date", "date:discharge")
    assert r.evidence_ids == ["s8"]
    assert verdict("Discharged home on March 12, 2025.").verdict == "SUPPORTED"


def test_relative_date_matches_the_resolved_absolute_date():
    assert verdict("No fever on 2025-03-12.").verdict == "SUPPORTED"
    assert verdict("No fever on post-op day 4.").reason == "date"


def test_lab_value_mismatch():
    r = verdict("Creatinine was 2.4 mg/dL on admission.")
    assert (r.verdict, r.reason) == ("CONTRADICTED", "value")
    assert verdict("Creatinine was 1.4 mg/dL on admission.").verdict == "SUPPORTED"


@pytest.mark.parametrize(
    "claim",
    [
        "Started warfarin 5 mg daily.",
        "Final diagnosis was pulmonary embolism.",
        "Reported dysuria.",
    ],
)
def test_entity_absent_from_notes_is_unsupported(claim):
    r = verdict(claim)
    assert r.verdict == "UNSUPPORTED" and r.reason is None and r.entity


def test_claim_without_typed_slot_is_model_judged():
    supported = verdict("The patient was counseled on a low-salt diet and daily weights.")
    assert supported.model_judged and supported.verdict == "SUPPORTED"
    assert supported.evidence_ids == ["s9"]
    unknown = verdict("The family visited every afternoon.")
    assert unknown.model_judged and unknown.verdict == "UNVERIFIABLE"


def test_dose_contradiction_wins_over_a_matching_date():
    r = verdict("Started metformin 850 mg BID.")
    assert r.reason == "dose"


def test_slot_values_are_compared_not_text_similarity():
    # Nearly identical wording, one digit apart: the slot comparison still fires.
    assert verdict("Home medications: metformin 500 mg PO BID.").verdict == "SUPPORTED"
    assert verdict("Home medications: metformin 5000 mg PO BID.").reason == "dose"


STALE = Notes(
    encounter_id="stale",
    sentences=[
        NoteSentence(id="s1", section="H&P", text="Home medications: lisinopril 10 mg PO daily."),
        NoteSentence(id="s2", section="Progress note", text="HD 2: no chest pain."),
        NoteSentence(id="s3", section="Progress note", text="HD 3: reports chest pain."),
        NoteSentence(
            id="s4",
            section="Discharge plan",
            text="Discharge medications: lisinopril 20 mg PO daily.",
        ),
        NoteSentence(id="s5", section="Discharge plan", text="Follow-up with cardiology."),
    ],
)


def stale(claim: str):
    (result,) = Verifier().check(STALE, claim)
    return result


def test_medication_claim_is_held_to_the_discharge_list_not_the_home_dose():
    # 10 mg matches the admission sentence but the discharge list says 20 mg: contradicted.
    r = stale("Discharged on lisinopril 10 mg daily.")
    assert (r.verdict, r.reason) == ("CONTRADICTED", "dose")
    assert r.evidence_ids == ["s4"] and r.source_value == "20 mg"
    assert stale("Discharged on lisinopril 20 mg daily.").verdict == "SUPPORTED"


def test_charts_without_a_discharge_section_keep_any_match_semantics():
    flat = Notes(
        sentences=[
            NoteSentence(id="s1", text="Home medications: lisinopril 10 mg PO daily."),
            NoteSentence(id="s2", text="Discharge medications: lisinopril 20 mg PO daily."),
        ]
    )
    (r,) = Verifier().check(flat, "Discharged on lisinopril 10 mg daily.")
    assert r.verdict == "SUPPORTED"  # no section labels, so any matching sentence passes


def test_finding_and_site_claims_still_pass_on_any_matching_sentence():
    # Documented limitation: polarity and laterality are not ranked by recency. The chart says
    # "no chest pain" on HD 2 and "reports chest pain" on HD 3, so either claim is supported.
    assert stale("Denied chest pain.").verdict == "SUPPORTED"
    assert stale("Reported chest pain.").verdict == "SUPPORTED"
