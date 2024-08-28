import math

from chartfaith.align import BM25, align_claim, tokenize


def test_bm25_matches_hand_computed_score():
    index = BM25([["a", "b"], ["a", "c"]])
    scores = index.scores(["b"])
    # idf = ln(1 + (2 - 1 + 0.5) / (1 + 0.5)) = ln 2; tf = 1; length = average length
    assert math.isclose(scores[0], math.log(2) * (1.5 + 1) / (1 + 1.5))
    assert scores[1] == 0.0


def test_rarer_terms_weigh_more():
    index = BM25([["x", "common"], ["y", "common"], ["z", "common"], ["w", "rare"]])
    assert index.idf["rare"] > index.idf["common"]


def test_tokenize_drops_stopwords_and_lowercases():
    assert tokenize("The Metformin dose is 500 mg") == ["metformin", "dose", "500", "mg"]


def test_alignment_ranks_the_matching_sentence_first_and_boosts_entities():
    sentences = [
        "Denies chest pain.",
        "Metformin 500 mg PO BID given.",
        "Follow-up with cardiology.",
        "Started warfarin 5 mg daily.",
    ]
    ids = ["s1", "s2", "s3", "s4"]
    index = BM25([tokenize(s) for s in sentences])
    keys = [set(), {"med:metformin"}, set(), {"med:warfarin"}]
    top = align_claim(
        "Discharged on metformin 1000 mg BID", {"med:metformin"}, index, ids, keys, k=2
    )
    assert [a.sentence_id for a in top] == ["s2", "s1"] or top[0].sentence_id == "s2"
    assert top[0].shared_entities == 1 and top[0].score > top[0].bm25
    assert len(top) == 2
