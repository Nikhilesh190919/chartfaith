import json
import os

import httpx
import pytest

from chartfaith.model import (
    Drafter,
    FakeDrafter,
    FakeJudge,
    Judge,
    Model,
    ModelConfigError,
    OpenAICompatModel,
)
from chartfaith.synth import build_dataset


def test_fake_judge_uses_content_word_jaccard_threshold():
    judge = FakeJudge()
    evidence = ["Counseled on low-salt diet and daily weights.", "Admission date: 2025-03-08."]
    hit = judge.judge("The patient was counseled on a low-salt diet and daily weights.", evidence)
    assert (hit.verdict, hit.evidence_index) == ("SUPPORTED", 0)
    miss = judge.judge("The family visited every afternoon.", evidence)
    assert miss.verdict == "UNVERIFIABLE"
    # {low, salt, diet} / {counseled, low, salt, diet, weights, daily, ...}: exactly below 0.5
    assert (
        judge.judge("low-salt diet", ["low-salt diet advised daily weights today"]).verdict
        == "UNVERIFIABLE"
    )


def test_fake_drafter_applies_the_seeded_plan():
    enc = build_dataset(7).encounters[0]
    draft = FakeDrafter().draft_summary(enc)
    assert draft == enc.draft_text
    assert draft != enc.reference_text
    for planted in enc.plan:
        assert planted.replacement in draft


def test_protocols_are_satisfied_structurally():
    assert isinstance(FakeDrafter(), Drafter)
    assert isinstance(FakeJudge(), Judge)
    model = OpenAICompatModel("http://localhost:1", "k", "m")
    assert isinstance(model, Model)


def _model(handler) -> OpenAICompatModel:
    return OpenAICompatModel(
        "http://llm.test/v1", "secret", "demo-model", transport=httpx.MockTransport(handler)
    )


def test_openai_compat_judge_parses_json_and_sends_expected_request():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        reply = (
            '```json\n{"verdict": "contradicted", "evidence": 1, "rationale": "dose differs"}\n```'
        )
        return httpx.Response(200, json={"choices": [{"message": {"content": reply}}]})

    result = _model(handler).judge("claim", ["a", "b"])
    assert (result.verdict, result.evidence_index, result.rationale) == (
        "CONTRADICTED",
        1,
        "dose differs",
    )
    assert seen["url"] == "http://llm.test/v1/chat/completions"
    assert seen["auth"] == "Bearer secret"
    assert seen["body"]["model"] == "demo-model" and seen["body"]["temperature"] == 0


def test_openai_compat_unparseable_reply_is_unverifiable():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": "not sure"}}]})

    assert _model(handler).judge("claim", ["a"]).verdict == "UNVERIFIABLE"


def test_openai_compat_draft_summary_sends_chart_sentences():
    enc = build_dataset(7).encounters[0]

    def handler(request: httpx.Request) -> httpx.Response:
        user = json.loads(request.content)["messages"][1]["content"]
        assert enc.notes.sentences[0].text in user and "[s01]" in user
        return httpx.Response(200, json={"choices": [{"message": {"content": " Drafted. "}}]})

    assert _model(handler).draft_summary(enc) == "Drafted."


def test_from_env_requires_all_three_variables():
    with pytest.raises(ModelConfigError, match="CHARTFAITH_LLM_MODEL"):
        OpenAICompatModel.from_env(
            {"CHARTFAITH_LLM_BASE_URL": "http://x", "CHARTFAITH_LLM_API_KEY": "k"}
        )
    model = OpenAICompatModel.from_env(
        {
            "CHARTFAITH_LLM_BASE_URL": "http://x/v1/",
            "CHARTFAITH_LLM_API_KEY": "k",
            "CHARTFAITH_LLM_MODEL": "m",
        }
    )
    assert model.model == "m"


@pytest.mark.live
@pytest.mark.skipif(os.environ.get("CHARTFAITH_LIVE") != "1", reason="set CHARTFAITH_LIVE=1")
def test_live_model_judges_a_claim():
    model = OpenAICompatModel.from_env()
    result = model.judge("The patient takes metformin 500 mg.", ["Metformin 500 mg PO BID."])
    assert result.verdict in {"SUPPORTED", "CONTRADICTED", "UNSUPPORTED", "UNVERIFIABLE"}
