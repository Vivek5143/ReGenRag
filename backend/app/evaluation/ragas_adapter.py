"""Isolated RAGAS evaluation adapter reusing ReGenRAG's LLM & embeddings.

Wraps the existing ``app.generation.llm.LLMClient`` and
``app.ingestion.embedder`` directly via ``ragas.llms.BaseRagasLLM`` and
``ragas.embeddings.BaseRagasEmbeddings`` without a separate provider SDK.

Evaluates the four core RAGAS metrics independently:
1. Context Precision (``LLMContextPrecisionWithReference``)
2. Context Recall (``LLMContextRecall``)
3. Faithfulness (``Faithfulness``)
4. Answer Relevancy (``AnswerRelevancy``)

Missing reference answers skip reference-dependent metrics explicitly rather
than fabricating scores. NaN, non-finite values, timeouts, HTTP 429s, and parse
errors are captured per metric as ``None`` + error message.
"""

from __future__ import annotations

import asyncio
import math
import threading
import typing as t
from contextvars import copy_context
from dataclasses import dataclass, field

from app.core.config import settings
from app.core.logging import get_logger
from app.generation import llm as llm_module
from app.generation.rate_limit import is_rate_limit_error
from app.ingestion import embedder

if t.TYPE_CHECKING:
    from langchain_core.outputs import LLMResult
    from ragas.dataset_schema import SingleTurnSample

logger = get_logger(__name__)

_adapter_lock = threading.Lock()
_llm_adapter_cls: type[t.Any] | None = None
_embeddings_adapter_cls: type[t.Any] | None = None


def _get_adapter_classes() -> tuple[type[t.Any], type[t.Any]]:
    """Lazily import RAGAS/LangChain and build adapter subclasses once."""
    global _llm_adapter_cls, _embeddings_adapter_cls
    if _llm_adapter_cls is not None and _embeddings_adapter_cls is not None:
        return _llm_adapter_cls, _embeddings_adapter_cls
    with _adapter_lock:
        if _llm_adapter_cls is not None and _embeddings_adapter_cls is not None:
            return _llm_adapter_cls, _embeddings_adapter_cls

        # BaseRagasLLM requires these result types. No LangChain provider is used.
        from langchain_core.outputs import Generation, LLMResult
        from ragas.embeddings import BaseRagasEmbeddings
        from ragas.llms import BaseRagasLLM
        from ragas.run_config import RunConfig

        class ReGenRAGLlmAdapter(BaseRagasLLM):
            """Adapts ReGenRAG's synchronous ``LLMClient`` to ``BaseRagasLLM``."""

            def __init__(
                self,
                client: llm_module.LLMClient,
                *,
                max_tokens: int | None = None,
            ) -> None:
                # BaseRagasLLM.generate uses stop_after_attempt. One attempt prevents
                # Tenacity from multiplying provider retries after an exhausted 429.
                super().__init__(run_config=RunConfig(max_retries=1))
                self._client = client
                self._max_tokens = max_tokens if max_tokens is not None else settings.ragas_max_tokens

            def is_finished(self, response: LLMResult) -> bool:
                return bool(response.generations and response.generations[0])

            def _complete_once(self, prompt_text: str) -> str:
                return self._client.complete(prompt_text, max_tokens=self._max_tokens)

            def generate_text(
                self,
                prompt: t.Any,
                n: int = 1,
                temperature: float = 0.01,
                stop: t.Optional[t.List[str]] = None,
                callbacks: t.Any = None,
            ) -> LLMResult:
                prompt_text = prompt.to_string() if hasattr(prompt, "to_string") else str(prompt)
                generations = [[Generation(text=self._complete_once(prompt_text))] for _ in range(max(1, n))]
                return LLMResult(generations=generations)

            async def agenerate_text(
                self,
                prompt: t.Any,
                n: int = 1,
                temperature: t.Optional[float] = 0.01,
                stop: t.Optional[t.List[str]] = None,
                callbacks: t.Any = None,
            ) -> LLMResult:
                prompt_text = prompt.to_string() if hasattr(prompt, "to_string") else str(prompt)
                tasks = [asyncio.to_thread(self._complete_once, prompt_text) for _ in range(max(1, n))]
                texts = await asyncio.gather(*tasks)
                generations = [[Generation(text=txt)] for txt in texts]
                return LLMResult(generations=generations)

        class ReGenRAGEmbeddingsAdapter(BaseRagasEmbeddings):
            """Adapts ReGenRAG's local ``embed_texts`` to ``BaseRagasEmbeddings``."""

            def __init__(
                self,
                embed_fn: t.Callable[[list[str]], list[list[float]]] | None = None,
            ) -> None:
                super().__init__()
                self._embed_fn = embed_fn if embed_fn is not None else embedder.embed_texts

            def embed_query(self, text: str) -> t.List[float]:
                return self._embed_fn([text])[0]

            def embed_documents(self, texts: t.List[str]) -> t.List[t.List[float]]:
                if not texts:
                    return []
                return self._embed_fn(list(texts))

            async def aembed_query(self, text: str) -> t.List[float]:
                return await asyncio.to_thread(self.embed_query, text)

            async def aembed_documents(self, texts: t.List[str]) -> t.List[t.List[float]]:
                return await asyncio.to_thread(self.embed_documents, texts)

        _llm_adapter_cls = ReGenRAGLlmAdapter
        _embeddings_adapter_cls = ReGenRAGEmbeddingsAdapter
        return _llm_adapter_cls, _embeddings_adapter_cls


def __getattr__(name: str) -> t.Any:
    if name == "ReGenRAGLlmAdapter":
        return _get_adapter_classes()[0]
    if name == "ReGenRAGEmbeddingsAdapter":
        return _get_adapter_classes()[1]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


@dataclass(frozen=True)
class RagasSampleScores:
    """Per-metric scores (never fabricated) and explicit error messages."""

    context_precision: float | None = None
    context_recall: float | None = None
    faithfulness: float | None = None
    answer_relevancy: float | None = None
    metric_errors: dict[str, str] = field(default_factory=dict)

    @property
    def scored_count(self) -> int:
        return sum(
            1
            for val in (
                self.context_precision,
                self.context_recall,
                self.faithfulness,
                self.answer_relevancy,
            )
            if val is not None
        )


def _normalize_score(value: object) -> float | None:
    """Return finite float rounded to 4 decimals in [0, 1], or None."""
    try:
        num = float(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    if not math.isfinite(num):
        return None
    # Clamp tiny floating-point overshoot (e.g. 1.0000002 or -1e-9).
    if -1e-6 <= num <= 1.0 + 1e-6:
        return round(min(1.0, max(0.0, num)), 4)
    return None


def _run_coroutine_sync(coro: t.Coroutine[t.Any, t.Any, t.Any], timeout_seconds: float) -> t.Any:
    """Execute ``coro`` safely whether or not an event loop is already running."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(asyncio.wait_for(coro, timeout=timeout_seconds))

    # Fallback when called from inside an active async context (e.g. AnyIO/FastAPI).
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(
            copy_context().run, asyncio.run, asyncio.wait_for(coro, timeout=timeout_seconds)
        ).result(timeout=timeout_seconds + 5.0)


def _score_single_metric(
    name: str,
    metric: t.Any,
    sample: SingleTurnSample,
    timeout_seconds: float,
) -> tuple[float | None, str | None]:
    """Score one RAGAS metric, returning ``(score, error_message)``."""
    try:
        raw = _run_coroutine_sync(metric.single_turn_ascore(sample), timeout_seconds)
    except asyncio.TimeoutError:
        return None, f"{name} timed out after {timeout_seconds}s"
    except Exception as exc:
        logger.warning("ragas metric failed metric=%s error=%s", name, type(exc).__name__)
        return None, f"{type(exc).__name__}: {exc}"

    score = _normalize_score(raw)
    if score is None:
        return None, f"{name} returned an invalid or non-finite score ({raw!r})"
    return score, None


def evaluate_sample(
    *,
    question: str,
    answer: str | None,
    retrieved_contexts: list[str],
    reference_answer: str | None = None,
    llm_client: llm_module.LLMClient | None = None,
    embed_fn: t.Callable[[list[str]], list[list[float]]] | None = None,
    timeout_seconds: float | None = None,
    strictness: int | None = None,
    max_retries: int | None = None,
    previous: RagasSampleScores | None = None,
) -> RagasSampleScores:
    """Evaluate one RAG response across the four RAGAS metrics independently.

    Skips reference-based metrics (Context Precision & Context Recall) with an
    explicit error entry when ``reference_answer`` is missing. Never fabricates
    a numeric score when a metric fails or returns NaN.
    """
    timeout = timeout_seconds if timeout_seconds is not None else settings.ragas_timeout_seconds
    retries = max_retries if max_retries is not None else settings.ragas_max_retries
    ar_strictness = (
        strictness if strictness is not None else settings.ragas_answer_relevancy_strictness
    )

    if not answer or not answer.strip():
        return RagasSampleScores(
            metric_errors={
                "context_precision": "Skipped: empty generated answer.",
                "context_recall": "Skipped: empty generated answer.",
                "faithfulness": "Skipped: empty generated answer.",
                "answer_relevancy": "Skipped: empty generated answer.",
            }
        )

    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics._answer_relevance import AnswerRelevancy
    from ragas.metrics._context_precision import LLMContextPrecisionWithReference
    from ragas.metrics._context_recall import LLMContextRecall
    from ragas.metrics._faithfulness import Faithfulness

    llm_adapter_cls, embeddings_adapter_cls = _get_adapter_classes()
    client = llm_client if llm_client is not None else llm_module.get_llm_client("ragas")
    ragas_llm = llm_adapter_cls(client, max_tokens=settings.ragas_max_tokens)
    ragas_embeddings = embeddings_adapter_cls(embed_fn)

    has_reference = bool(reference_answer and reference_answer.strip())
    has_contexts = bool(retrieved_contexts)

    sample = SingleTurnSample(
        user_input=question,
        response=answer,
        retrieved_contexts=retrieved_contexts,
        reference=reference_answer.strip() if has_reference else None,
    )

    metrics = {
        "context_precision": LLMContextPrecisionWithReference(llm=ragas_llm, max_retries=retries),
        "context_recall": LLMContextRecall(llm=ragas_llm, max_retries=retries),
        "faithfulness": Faithfulness(llm=ragas_llm, max_retries=retries),
        "answer_relevancy": AnswerRelevancy(
            llm=ragas_llm, embeddings=ragas_embeddings, strictness=ar_strictness,
        ),
    }
    scores: dict[str, float | None] = {}
    errors: dict[str, str] = {}
    rate_limited = False
    for name, metric in metrics.items():
        scores[name] = getattr(previous, name, None)
        if scores[name] is not None:
            continue
        if name in ("context_precision", "context_recall") and not has_reference:
            errors[name] = "Skipped: missing reference_answer."
        elif name != "answer_relevancy" and not has_contexts:
            errors[name] = "Skipped: no retrieved contexts."
        elif rate_limited:
            errors[name] = "Deferred after HTTP 429."
        else:
            scores[name], error = _score_single_metric(name, metric, sample, timeout)
            if error:
                errors[name] = error
                rate_limited = is_rate_limit_error(error)

    return RagasSampleScores(
        context_precision=scores["context_precision"],
        context_recall=scores["context_recall"],
        faithfulness=scores["faithfulness"],
        answer_relevancy=scores["answer_relevancy"],
        metric_errors=errors,
    )
