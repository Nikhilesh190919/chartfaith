"""Model interfaces: a drafter that writes summaries and a judge for claims with no typed slot.

Tests and the default demo use the deterministic fakes; `OpenAICompatModel` talks to any
OpenAI-compatible chat endpoint and is configured only through environment variables.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import httpx

from chartfaith.align import STOPWORDS, tokenize
from chartfaith.schemas import compose_summary

if TYPE_CHECKING:
    from chartfaith.schemas import Encounter

JUDGE_VERDICTS = ("SUPPORTED", "CONTRADICTED", "UNSUPPORTED", "UNVERIFIABLE")


@dataclass(frozen=True)
class JudgeResult:
    verdict: str
    rationale: str = ""
    evidence_index: int | None = None  # which evidence sentence the verdict rests on


@runtime_checkable
class Drafter(Protocol):
    def draft_summary(self, encounter: Encounter) -> str: ...


@runtime_checkable
class Judge(Protocol):
    def judge(self, claim: str, evidence: Sequence[str]) -> JudgeResult: ...


@runtime_checkable
class Model(Drafter, Judge, Protocol):
    """A model that can both draft a summary and judge a claim."""


class FakeDrafter:
    """Stands in for an LLM that makes known mistakes.

    Returns the generator's reference summary with the seeded perturbation plan applied.
    """

    def draft_summary(self, encounter: Encounter) -> str:
        replacements = {p.unit_id: p.replacement for p in encounter.plan}
        text, _ = compose_summary(encounter.sentences, replacements)
        return text


def content_words(text: str) -> set[str]:
    return {t for t in tokenize(text) if t not in STOPWORDS and not t.isdigit()}


class FakeJudge:
    """SUPPORTED when content-word Jaccard with the best evidence sentence is at least 0.5."""

    threshold = 0.5

    def judge(self, claim: str, evidence: Sequence[str]) -> JudgeResult:
        claim_words = content_words(claim)
        best, best_index = 0.0, None
        for i, sentence in enumerate(evidence):
            words = content_words(sentence)
            union = claim_words | words
            score = len(claim_words & words) / len(union) if union else 0.0
            if score > best:
                best, best_index = score, i
        if best >= self.threshold:
            return JudgeResult("SUPPORTED", f"content-word Jaccard {best:.2f}", best_index)
        return JudgeResult("UNVERIFIABLE", f"best content-word Jaccard {best:.2f}", best_index)


class ModelConfigError(RuntimeError):
    pass


class OpenAICompatModel:
    """Drafts and judges through an OpenAI-compatible `/chat/completions` endpoint."""

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        *,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self._client = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout,
            transport=transport,
        )

    @classmethod
    def from_env(cls, env: dict[str, str] | None = None) -> OpenAICompatModel:
        env = dict(os.environ) if env is None else env
        names = ("CHARTFAITH_LLM_BASE_URL", "CHARTFAITH_LLM_API_KEY", "CHARTFAITH_LLM_MODEL")
        missing = [n for n in names if not env.get(n)]
        if missing:
            raise ModelConfigError(f"set {', '.join(missing)} to use the OpenAI-compatible model")
        return cls(*(env[n] for n in names))

    def _chat(self, system: str, user: str) -> str:
        response = self._client.post(
            "/chat/completions",
            json={
                "model": self.model,
                "temperature": 0,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            },
        )
        response.raise_for_status()
        return response.json()["choices"][0]["message"]["content"]

    def draft_summary(self, encounter: Encounter) -> str:
        chart = "\n".join(f"[{s.id}] {s.text}" for s in encounter.notes.sentences)
        return self._chat(
            "You write hospital discharge summaries from encounter notes. Write 8 to 14 short, "
            "declarative sentences in plain text, with no headings or bullets.",
            f"Encounter notes:\n{chart}\n\nWrite the discharge summary.",
        ).strip()

    def judge(self, claim: str, evidence: Sequence[str]) -> JudgeResult:
        lines = "\n".join(f"[{i}] {e}" for i, e in enumerate(evidence))
        reply = self._chat(
            "You check one claim from a discharge summary against chart sentences. Reply with "
            'only JSON: {"verdict": "SUPPORTED|CONTRADICTED|UNSUPPORTED", "evidence": <index or '
            'null>, "rationale": "<one sentence>"}.',
            f"Claim: {claim}\n\nChart sentences:\n{lines}",
        )
        match = re.search(r"\{.*\}", reply, re.DOTALL)
        try:
            data = json.loads(match.group(0)) if match else {}
        except json.JSONDecodeError:
            data = {}
        verdict = str(data.get("verdict", "")).upper()
        if verdict not in JUDGE_VERDICTS[:3]:
            return JudgeResult("UNVERIFIABLE", "model reply could not be parsed")
        index = data.get("evidence")
        return JudgeResult(
            verdict,
            str(data.get("rationale", "")),
            index if isinstance(index, int) and 0 <= index < len(evidence) else None,
        )
