import numpy as np

from chartfaith.baseline import best_similarity, cosine, hash_vector, tune_threshold


def test_hash_vector_is_deterministic_and_self_similar():
    a = hash_vector("Discharged on metformin 500 mg BID")
    assert np.array_equal(a, hash_vector("discharged on  metformin 500 mg bid"))
    assert abs(cosine(a, a) - 1.0) < 1e-12


def test_unrelated_text_scores_lower_than_near_duplicate():
    claim = "Discharged on metformin 500 mg BID"
    near = "Discharge meds: metformin 500 mg PO BID"
    far = "Follow-up with cardiology next month"
    assert cosine(hash_vector(claim), hash_vector(near)) > cosine(
        hash_vector(claim), hash_vector(far)
    )


def test_one_digit_dose_error_barely_moves_the_cosine():
    source = ["Metformin 500 mg PO BID given."]
    right = best_similarity("Metformin 500 mg BID", source)
    wrong = best_similarity("Metformin 5000 mg BID", source)
    assert right - wrong < 0.2


def test_best_similarity_takes_the_maximum_over_sentences():
    sentences = ["Admission date: 2025-03-08.", "Started warfarin 5 mg daily."]
    assert best_similarity("Started warfarin 5 mg daily", sentences) > 0.9
    assert best_similarity("anything", []) == 0.0


def test_tune_threshold_maximizes_f1():
    scores = [0.1, 0.2, 0.3, 0.7, 0.8, 0.9]
    errors = [True, True, False, False, False, False]
    t = tune_threshold(scores, errors)
    assert 0.2 < t.value < 0.3
    assert (t.precision, t.recall, t.f1) == (1.0, 1.0, 1.0)


def test_tune_threshold_prefers_the_lowest_of_tied_thresholds():
    t = tune_threshold([0.1, 0.9], [True, False])
    assert 0.1 < t.value < 0.9
