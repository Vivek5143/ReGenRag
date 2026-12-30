"""Unit tests for the isolated RAGAS adapter (zero live LLM calls)."""

from __future__ import annotations

import asyncio
import math

import pytest

from app.core.exceptions import LLMError
from app.evaluation import ragas_adapter


class _FakeLLM:
    def __init__(self, response: str = '{"ok": true}', error: Exception | None = None):
        self.response = response
        self.error = error
        self.calls: list[tuple[str, int]] = []

    def complete(self, prompt: str, *, max_tokens: int = 512) -> str:
        self.calls.append((prompt, max_tokens))
        if self.error is not None:
            raise self.error
        return self.response


def test_normalize_score_rejects_invalid_and_non_finite():
    assert ragas_adapter._normalize_score(0.875) == 0.875
    assert ragas_adapter._normalize_score(1.0000001) == 1.0
    assert ragas_adapter._normalize_score(-0.0000001) == 0.0
    assert ragas_adapter._normalize_score(float("nan")) is None
    assert ragas_adapter._normalize_score(float("inf")) is None
    assert ragas_adapter._normalize_score("invalid") is None
    assert ragas_adapter._normalize_score(1.5) is None
    assert ragas_adapter._normalize_score(-0.2) is None


def test_llm_adapter_delegates_sync_and_async_with_ragas_max_tokens():
    fake = _FakeLLM(response="hello")
    adapter = ragas_adapter.ReGenRAGLlmAdapter(fake, max_tokens=777)

    res = adapter.generate_text("prompt A", n=1)
    assert res.generations[0][0].text == "hello"
    assert adapter.is_finished(res) is True

    ares = asyncio.run(adapter.agenerate_text("prompt B", n=2))
    assert len(ares.generations) == 2
    assert all(call[1] == 777 for call in fake.calls)


def test_embeddings_adapter_delegates_to_provided_embedder():
    calls: list[list[str]] = []

    def fake_embed(texts: list[str]) -> list[list[float]]:
        calls.append(texts)
        return [[0.1, 0.2, 0.3] for _ in texts]

    emb = ragas_adapter.ReGenRAGEmbeddingsAdapter(fake_embed)
    assert emb.embed_query("hi") == [0.1, 0.2, 0.3]
    assert emb.embed_documents(["a", "b"]) == [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]]
    assert asyncio.run(emb.aembed_query("async")) == [0.1, 0.2, 0.3]
    assert asyncio.run(emb.aembed_documents([])) == []
    assert len(calls) == 3


def test_evaluate_sample_skips_when_answer_empty():
    scores = ragas_adapter.evaluate_sample(
        question="What?",
        answer="   ",
        retrieved_contexts=["ctx"],
        reference_answer="ref",
        llm_client=_FakeLLM(),
        embed_fn=lambda texts: [[1.0] * 3 for _ in texts],
    )
    assert scores.scored_count == 0
    assert set(scores.metric_errors.keys()) == {
        "context_precision",
        "context_recall",
        "faithfulness",
        "answer_relevancy",
    }


def test_evaluate_sample_missing_reference_skips_reference_metrics(monkeypatch):
    def fake_score(name, metric, sample, timeout):
        return 0.9, None

    monkeypatch.setattr(ragas_adapter, "_score_single_metric", fake_score)
    scores = ragas_adapter.evaluate_sample(
        question="What?",
        answer="Answer text",
        retrieved_contexts=["ctx"],
        reference_answer=None,
        llm_client=_FakeLLM(),
        embed_fn=lambda texts: [[1.0] * 3 for _ in texts],
    )
    assert scores.context_precision is None
    assert scores.context_recall is None
    assert "missing reference_answer" in scores.metric_errors["context_precision"]
    assert "missing reference_answer" in scores.metric_errors["context_recall"]
    assert scores.faithfulness == 0.9
    assert scores.answer_relevancy == 0.9


def test_evaluate_sample_handles_metric_failure_timeout_and_nan(monkeypatch):
    class _TimeoutMetric:
        async def single_turn_ascore(self, sample):
            raise asyncio.TimeoutError()

    class _NanMetric:
        async def single_turn_ascore(self, sample):
            return math.nan

    class _ErrorMetric:
        async def single_turn_ascore(self, sample):
            raise LLMError("HTTP 429 RESOURCE_EXHAUSTED")

    val, err = ragas_adapter._score_single_metric("faithfulness", _TimeoutMetric(), None, 1.0)  # type: ignore[arg-type]
    assert val is None and "timed out" in (err or "")

    val, err = ragas_adapter._score_single_metric("faithfulness", _NanMetric(), None, 1.0)  # type: ignore[arg-type]
    assert val is None and "invalid" in (err or "").lower()

    val, err = ragas_adapter._score_single_metric("faithfulness", _ErrorMetric(), None, 1.0)  # type: ignore[arg-type]
    assert val is None and "429" in (err or "")
