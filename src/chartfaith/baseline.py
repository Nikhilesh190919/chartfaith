"""A single-score baseline: hashing-vector cosine between a claim and its best source sentence.

A claim is flagged when that cosine falls below a threshold tuned for F1 on a small dev split.
It is what a similarity-based hallucination check does, and it is what chartfaith is compared to.
"""

from __future__ import annotations

import zlib
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

DIM = 1024
NGRAM = 3


def hash_vector(text: str, dim: int = DIM, ngram: int = NGRAM) -> np.ndarray:
    """Signed hashing vector of character n-grams (crc32, so it is stable across runs)."""
    padded = f" {' '.join(text.lower().split())} "
    vec = np.zeros(dim)
    for i in range(max(1, len(padded) - ngram + 1)):
        h = zlib.crc32(padded[i : i + ngram].encode("utf-8"))
        vec[h % dim] += 1.0 if (h >> 16) & 1 else -1.0
    return vec


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(a @ b) / denom if denom else 0.0


def best_similarity(claim: str, sentences: Sequence[str]) -> float:
    claim_vec = hash_vector(claim)
    return max((cosine(claim_vec, hash_vector(s)) for s in sentences), default=0.0)


@dataclass(frozen=True)
class Threshold:
    value: float
    f1: float
    precision: float
    recall: float


def tune_threshold(scores: Sequence[float], is_error: Sequence[bool]) -> Threshold:
    """Threshold t maximizing F1 of "flag when score < t" against the error labels.

    Candidates are midpoints between consecutive distinct scores; ties keep the lowest t.
    """
    ordered = sorted(set(scores))
    candidates = [ordered[0] - 1e-6]
    candidates += [(a + b) / 2 for a, b in zip(ordered, ordered[1:], strict=False)]
    candidates.append(ordered[-1] + 1e-6)
    best = Threshold(candidates[0], -1.0, 0.0, 0.0)
    positives = sum(is_error)
    for t in candidates:
        tp = sum(1 for s, e in zip(scores, is_error, strict=True) if s < t and e)
        flagged = sum(1 for s in scores if s < t)
        precision = tp / flagged if flagged else 0.0
        recall = tp / positives if positives else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if f1 > best.f1 + 1e-12:
            best = Threshold(round(t, 4), f1, precision, recall)
    return best
