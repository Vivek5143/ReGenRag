"""Answer generation from a question and retrieved evidence.

Builds the baseline RAG prompt and sends it to the configured LLM client. This
is a plain single-shot generation — no grading, criticism, or retries (those
belong to later self-healing phases).
"""

from __future__ import annotations

from app.core.config import settings
from app.core.exceptions import LLMError
from app.core.logging import get_logger
from app.generation import llm, prompt
from app.retrieval.query_intent import QueryIntent

logger = get_logger(__name__)


def generate_answer(
    question: str,
    context: str,
    *,
    client: llm.LLMClient | None = None,
    intent: QueryIntent | None = None,
    section_aware: bool = False,
    evidence_incomplete: bool = False,
) -> str:
    """Generate a grounded answer for ``question`` given ``context``.

    Returns the raw answer text. Any provider failure surfaces as ``LLMError``;
    an explicitly supplied ``client`` (used by tests) bypasses provider config.
    Optional ``intent``, ``section_aware``, and ``evidence_incomplete`` steer
    prompt structure without extra LLM calls.
    """
    prompt_text = prompt.build_baseline_prompt(
        question,
        context,
        intent=intent,
        section_aware=section_aware,
        evidence_incomplete=evidence_incomplete,
    )
    llm_client = client if client is not None else llm.get_llm_client("generation")

    try:
        answer = llm_client.complete(prompt_text, max_tokens=settings.llm_max_tokens)
    except LLMError:
        raise
    except Exception as exc:
        logger.error("llm call failed error=%s", type(exc).__name__)
        raise LLMError("LLM call failed.") from exc

    if not answer:
        raise LLMError("LLM returned an empty answer")

    logger.info("answer generated chars=%s", len(answer))
    return answer.strip()
