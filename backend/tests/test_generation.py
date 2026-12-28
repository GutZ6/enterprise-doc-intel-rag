import json
from types import SimpleNamespace

import pytest

from app.services import generation


def _mock_llm(monkeypatch, response_content=None, error=None):
    def create(**_kwargs):
        if error is not None:
            raise error
        return SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content=response_content),
                    delta=SimpleNamespace(content=response_content),
                )
            ]
        )

    client = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    monkeypatch.setattr(generation, "_client", client)


@pytest.mark.parametrize(
    ("answer", "num_chunks", "expected"),
    [
        ("A claim [1].", 1, [1]),
        ("Claims [1][3].", 3, [1, 3]),
        ("Repeated [1], then [1] again.", 1, [1]),
        ("Out of range [99] and zero [0].", 3, []),
        ("No citations here.", 3, []),
    ],
)
def test_extract_used_citations(answer, num_chunks, expected):
    assert generation.extract_used_citations(answer, num_chunks) == expected


def test_empty_context_abstains_without_calling_llm(monkeypatch):
    _mock_llm(monkeypatch, error=AssertionError("LLM must not be called"))

    assert generation.generate_grounded_answer("question", []) == (
        generation.ABSTAIN_TEXT,
        [],
    )
    assert list(generation.stream_grounded_answer("question", [])) == [
        generation.ABSTAIN_TEXT
    ]
    assert generation.verify_faithfulness(
        "question", generation.ABSTAIN_TEXT, []
    ) == {
        "grounded_score": 1.0,
        "verdict": "grounded",
        "unsupported_claims": [],
    }


@pytest.mark.parametrize(
    "judge_result",
    [
        {"grounded_score": 0.95, "verdict": "grounded", "unsupported_claims": []},
        {"grounded_score": 0.65, "verdict": "partial", "unsupported_claims": ["claim"]},
        {"grounded_score": 0.2, "verdict": "unsupported", "unsupported_claims": ["claim"]},
    ],
)
def test_verify_faithfulness_parses_supported_verdicts(monkeypatch, judge_result):
    _mock_llm(monkeypatch, json.dumps(judge_result))
    chunks = [{"filename": "source.txt", "content": "grounded context"}]

    result = generation.verify_faithfulness("question", "answer", chunks)

    assert result == judge_result


def test_verify_faithfulness_falls_back_on_malformed_json(monkeypatch):
    _mock_llm(monkeypatch, "not valid JSON")
    chunks = [{"filename": "source.txt", "content": "grounded context"}]

    assert generation.verify_faithfulness("question", "answer", chunks) == {
        "grounded_score": None,
        "verdict": "unverified",
        "unsupported_claims": [],
    }


def test_stream_grounded_answer_propagates_llm_error_cleanly(monkeypatch):
    _mock_llm(monkeypatch, error=RuntimeError("provider unavailable"))
    chunks = [{"filename": "source.txt", "content": "grounded context"}]

    with pytest.raises(RuntimeError, match="provider unavailable"):
        list(generation.stream_grounded_answer("question", chunks))
