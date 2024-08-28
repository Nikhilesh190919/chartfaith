from chartfaith.claims import split_claims, split_sentences

TEXT = "Started metformin 500 mg BID and lisinopril 10 mg daily."


def test_coordinated_medications_split_with_exact_spans():
    claims = split_claims(TEXT)
    assert [c.text for c in claims] == ["Started metformin 500 mg BID", "lisinopril 10 mg daily."]
    assert [(c.start, c.end) for c in claims] == [(0, 28), (33, 56)]
    assert all(TEXT[c.start : c.end] == c.text for c in claims)
    assert {c.sentence for c in claims} == {0}


def test_and_without_entity_on_both_sides_does_not_split():
    assert len(split_claims("Counseled on low-salt diet and daily weights.")) == 1
    assert len(split_claims("Pain in left and right knee.")) == 1


def test_semicolon_splits_clauses_with_entities():
    claims = split_claims("No fever; reports cough.")
    assert [c.text for c in claims] == ["No fever", "reports cough."]


def test_negation_scope_blocks_split_at_and():
    assert len(split_claims("Denied chest pain and cough.")) == 1
    assert len(split_claims("Reported cough and fever.")) == 2


def test_sentences_keep_abbreviations_and_decimals_together():
    text = "Pt. was seen by Dr. Lee. Creatinine was 1.4 mg/dL. Plan below."
    spans = split_sentences(text)
    assert [text[a:b] for a, b in spans] == [
        "Pt. was seen by Dr. Lee.",
        "Creatinine was 1.4 mg/dL.",
        "Plan below.",
    ]


def test_claim_ids_and_sentence_indexes():
    claims = split_claims("Denied fever. Started metformin 500 mg BID and warfarin 5 mg daily.")
    assert [c.id for c in claims] == ["c01", "c02", "c03"]
    assert [c.sentence for c in claims] == [0, 1, 1]
