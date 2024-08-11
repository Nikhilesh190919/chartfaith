"""Pick the note sentences most relevant to a claim: BM25 plus a boost for shared entities."""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
STOPWORDS = frozenset(
    "a an and are as at be by for from has have in is it of on or the to was were with".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class BM25:
    """Okapi BM25 over a small fixed corpus, written from scratch (no external ranking library)."""

    def __init__(self, docs: Sequence[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self.docs = [Counter(d) for d in docs]
        self.lengths = [len(d) for d in docs]
        self.avg_len = (sum(self.lengths) / len(self.lengths)) if docs else 0.0
        df: Counter[str] = Counter()
        for doc in self.docs:
            df.update(doc.keys())
        n = len(self.docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}

    def scores(self, query: Sequence[str]) -> list[float]:
        out: list[float] = []
        for doc, length in zip(self.docs, self.lengths, strict=True):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_len) if self.avg_len else 0.0
            total = 0.0
            for term in set(query):
                tf = doc.get(term, 0)
                if tf:
                    total += self.idf[term] * tf * (self.k1 + 1) / (tf + norm)
            out.append(total)
        return out


@dataclass(frozen=True)
class Alignment:
    sentence_id: str
    score: float
    bm25: float
    shared_entities: int


ENTITY_BOOST = 2.0


def align_claim(
    claim_text: str,
    claim_keys: set[str],
    index: BM25,
    sentence_ids: Sequence[str],
    sentence_keys: Sequence[set[str]],
    k: int = 5,
) -> list[Alignment]:
    """Top-k sentences for a claim, ranked by BM25 + ENTITY_BOOST per shared entity key."""
    raw = index.scores(tokenize(claim_text))
    ranked = [
        Alignment(
            sentence_ids[i],
            raw[i] + ENTITY_BOOST * len(claim_keys & sentence_keys[i]),
            raw[i],
            len(claim_keys & sentence_keys[i]),
        )
        for i in range(len(sentence_ids))
    ]
    ranked.sort(key=lambda a: (-a.score, a.sentence_id))
    return ranked[:k]
