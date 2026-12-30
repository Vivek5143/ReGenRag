"""Exercise the HTTP boundary without credentials, downloads, or live requests."""

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import httpx
import pytest
from pydantic import ValidationError

from app.core.config import Settings
from app.core.exceptions import LLMConfigError, LLMError
from app.evaluation.ragas_adapter import ReGenRAGLlmAdapter
from app.generation import llm
from app.generation.rate_limit import ProviderLimiter, parse_retry_delay_seconds


@pytest.fixture()
def config(monkeypatch: pytest.MonkeyPatch) -> Settings:
    config = Settings(_env_file=None, llm_provider="groq", llm_fallback_provider="",
                      groq_api_key="mock-primary", gemini_api_key="mock-secondary",
                      gemini_model="fallback-model", llm_request_delay_seconds=0,
                      llm_retry_base_delay_seconds=0, llm_max_retries=1)
    monkeypatch.setattr(llm, "settings", config)
    monkeypatch.setattr(llm, "_client", None)
    monkeypatch.setattr(llm, "_limiters", {})
    return config


def response(status: int, body: dict, **headers: str) -> httpx.Response:
    return httpx.Response(status, request=httpx.Request("POST", "https://example.test"),
                          json=body, headers=headers)


def groq_reply(content: str = "ok", finish: str = "stop") -> httpx.Response:
    return response(200, {"choices": [{"finish_reason": finish, "message": {"content": content}}]})


def gemini_reply() -> httpx.Response:
    return response(200, {"candidates": [{"content": {"parts": [{"text": '{"score": 1}'}]}}]})


def test_defaults_and_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    for key in ("LLM_PROVIDER", "LLM_MAX_CONCURRENCY", "LLM_REQUEST_DELAY_SECONDS",
                "RAGAS_MIN_REQUEST_INTERVAL_SECONDS", "LLM_MAX_RETRIES", "RAGAS_RATE_LIMIT_MAX_RETRIES"):
        monkeypatch.delenv(key, raising=False)
    defaults = Settings(_env_file=None)
    assert defaults.llm_provider == "groq"
    assert defaults.llm_max_concurrency == 1
    assert defaults.llm_request_delay_seconds == 5
    assert defaults.llm_max_retries == 5
    for invalid in ({"llm_max_concurrency": 0}, {"llm_max_retries": 6},
                    {"llm_request_delay_seconds": -1}):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, **invalid)
    monkeypatch.setenv("RAGAS_MIN_REQUEST_INTERVAL_SECONDS", "4")
    assert Settings(_env_file=None).llm_request_delay_seconds == 4
    monkeypatch.setenv("LLM_REQUEST_DELAY_SECONDS", "7")
    assert Settings(_env_file=None).llm_request_delay_seconds == 7


def test_groq_stage_routing_and_json_mode(config: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    small = "openai/gpt-oss-20b"
    large = "openai/gpt-oss-120b"
    stages = {"relevance": small, "rewriting": small, "generation": large,
              "verification": small, "ragas": large}
    post = Mock(return_value=groq_reply('{"score": 1}'))
    monkeypatch.setattr(httpx, "post", post)
    for stage, model in stages.items():
        assert llm.get_llm_client(stage).complete("JSON", max_tokens=512) == '{"score": 1}'
        url = post.call_args.args[0]
        payload = post.call_args.kwargs["json"]
        assert url == "https://api.groq.com/openai/v1/chat/completions"
        assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer mock-primary"
        assert config.groq_api_key not in str(payload) + url
        assert payload["model"] == model
        assert payload["max_completion_tokens"] == 512
        assert "max_tokens" not in payload
        assert payload["reasoning_effort"] == "low"
        assert payload["include_reasoning"] is False
        assert "reasoning_format" not in payload
        if stage == "generation":
            assert "response_format" not in payload
        else:
            assert payload["response_format"] == {"type": "json_object"}
        setattr(config, f"groq_{stage}_model", stage + "-override")
        llm.get_llm_client(stage).complete("JSON")
        assert post.call_args.kwargs["json"]["model"] == stage + "-override"
        assert "reasoning_effort" not in post.call_args.kwargs["json"]
        assert "include_reasoning" not in post.call_args.kwargs["json"]


@pytest.mark.parametrize("stage", ["verification", "ragas"])
def test_gpt_oss_completion_limits_and_visible_content(
    config: Settings, monkeypatch: pytest.MonkeyPatch, stage: llm.Stage,
) -> None:
    post = Mock(return_value=response(200, {"choices": [{
        "finish_reason": "stop",
        "message": {"content": '{"score": 1}', "reasoning": "ignored"},
    }]}))
    monkeypatch.setattr(httpx, "post", post)
    client = llm.get_llm_client(stage)
    assert client.complete("Return JSON", max_tokens=65_536) == '{"score": 1}'
    assert post.call_args.kwargs["json"]["max_completion_tokens"] == 65_536
    for invalid in (0, 65_537):
        with pytest.raises(LLMConfigError, match="max_completion_tokens"):
            client.complete("Return JSON", max_tokens=invalid)
    assert post.call_count == 1
    post.return_value = groq_reply('{"score": 1}', finish="length")
    with pytest.raises(LLMError, match="token limit"):
        client.complete("Return JSON")


def test_switch_and_fallback_isolate_credentials(config: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    config.llm_fallback_provider = "gemini"
    post = Mock(side_effect=[response(429, {}), response(503, {}), gemini_reply(), gemini_reply()])
    monkeypatch.setattr(httpx, "post", post)
    assert llm.get_llm_client("verification").complete("JSON") == '{"score": 1}'
    assert post.call_count == 3
    call = post.call_args
    assert "googleapis.com/v1beta/models/fallback-model:" in call.args[0]
    assert "mock-primary" not in str(call)
    assert "mock-secondary" not in call.args[0]
    assert call.kwargs["headers"]["x-goog-api-key"] == "mock-secondary"
    assert call.kwargs["json"]["generationConfig"]["responseMimeType"] == "application/json"
    config.llm_provider = "gemini"
    config.llm_fallback_provider = ""
    assert llm.get_llm_client().complete("answer") == '{"score": 1}'
    assert "responseMimeType" not in post.call_args.kwargs["json"]["generationConfig"]


def test_permanent_failure_no_retry_or_fallback(config: Settings, monkeypatch: pytest.MonkeyPatch,
                                               caplog: pytest.LogCaptureFixture) -> None:
    config.llm_fallback_provider = "gemini"
    post = Mock(return_value=response(401, {"error": {"message": config.groq_api_key}}))
    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(LLMError, match="401") as failure:
        llm.get_llm_client().complete("private")
    assert post.call_count == 1
    assert config.groq_api_key not in str(failure.value) + caplog.text
    config.groq_api_key = ""
    with pytest.raises(LLMConfigError, match="GROQ_API_KEY"):
        llm.get_llm_client()


@pytest.mark.parametrize("reply", [groq_reply(""), groq_reply("partial", "length"),
                                    groq_reply("not-json"), response(200, {"choices": []})])
def test_invalid_structured_reply_fails_closed(config: Settings, monkeypatch: pytest.MonkeyPatch,
                                              reply: httpx.Response) -> None:
    post = Mock(return_value=reply)
    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(LLMError):
        llm.get_llm_client("ragas").complete("JSON")
    assert post.call_count == 1


def test_retry_after_shared_across_stages(config: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    now = [0.0]
    starts: list[float] = []

    def sleep(seconds: float) -> None:
        now[0] += seconds

    def send(*args: object, **kwargs: object) -> httpx.Response:
        starts.append(now[0])
        if len(starts) == 1:
            return response(429, {}, **{"Retry-After": "80"})
        return groq_reply("{}")

    limiter = ProviderLimiter(min_interval_seconds=5, clock_fn=lambda: now[0], sleep_fn=sleep)
    monkeypatch.setitem(llm._limiters, "groq", limiter)
    monkeypatch.setattr(httpx, "post", send)
    llm.get_llm_client("relevance").complete("JSON")
    llm.get_llm_client("generation").complete("answer")
    assert starts[0] == 0 and starts[1] >= 80 and starts[2] - starts[1] == 5
    assert parse_retry_delay_seconds(None, retry_after_header="Thu, 01 Jan 1970 00:00:30 GMT") == 0
    assert parse_retry_delay_seconds(None, retry_after_header="inf") is None


def test_ragas_does_not_multiply_retries(config: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    config.llm_max_retries = 5
    post = Mock(return_value=response(429, {}))
    monkeypatch.setattr(httpx, "post", post)
    adapter = ReGenRAGLlmAdapter(llm.get_llm_client("ragas"))
    with pytest.raises(LLMError, match="429"):
        asyncio.run(adapter.generate("JSON"))
    assert post.call_count == 6


def test_concurrent_requests_share_provider_slots(config: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    entered = threading.Event()
    release = threading.Event()
    second = threading.Event()

    def send(*args: object, **kwargs: object) -> httpx.Response:
        if entered.is_set():
            second.set()
        entered.set()
        assert release.wait(3)
        return groq_reply("{}")

    monkeypatch.setattr(httpx, "post", send)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(llm.get_llm_client("generation").complete, "a")
        assert entered.wait(2)
        other = pool.submit(llm.get_llm_client("ragas").complete, "b")
        try:
            assert not second.wait(0.1)
        finally:
            release.set()
        assert first.result() == other.result() == "{}"
        assert second.is_set()


def test_model_check_detects_unavailable_ids_and_checks_gemini(
    config: Settings, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    from app.generation import check_models

    config.llm_fallback_provider = "gemini"
    get = Mock(side_effect=[
        response(200, {"data": [{"id": config.groq_relevance_model},
                                {"id": config.groq_generation_model, "active": False}]}),
        response(200, {"supportedGenerationMethods": ["generateContent"]}),
    ])
    monkeypatch.setattr(httpx, "get", get)
    assert check_models.main() == 1
    output = capsys.readouterr().out
    assert f"unavailable: {config.groq_generation_model}" in output
    assert "mock-primary" not in output and "mock-secondary" not in output
    assert get.call_count == 2
    assert get.call_args_list[0].args[0] == "https://api.groq.com/openai/v1/models"
    assert get.call_args.args[0].endswith("/models/fallback-model")
    assert get.call_args.kwargs["headers"] == {"x-goog-api-key": "mock-secondary"}
    config.llm_fallback_provider = ""
    get.side_effect = [response(200, {"data": [
        {"id": config.groq_relevance_model}, {"id": config.groq_generation_model},
    ]})]
    assert check_models.main() == 0


def test_gemini_primary_retries_429(config: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    config.llm_provider = "gemini"
    post = Mock(side_effect=[response(429, {}), gemini_reply()])
    monkeypatch.setattr(httpx, "post", post)
    assert llm.get_llm_client("ragas").complete("JSON") == '{"score": 1}'
    assert post.call_count == 2


def test_fallback_stays_within_five_retries(config: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    config.llm_fallback_provider = "gemini"
    config.llm_max_retries = 5
    post = Mock(return_value=response(429, {}))
    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(LLMError, match="429"):
        llm.get_llm_client("ragas").complete("JSON")
    assert post.call_count == 6
    assert "googleapis.com" in post.call_args.args[0]


def test_all_ragas_metrics_use_structured_groq_responses(
    config: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Run the real RAGAS prompts and parsers with scripted HTTP and embeddings."""
    from app.evaluation import ragas_adapter

    monkeypatch.setenv("RAGAS_DO_NOT_TRACK", "true")
    post = Mock(side_effect=[
        groq_reply('{"reason":"direct evidence","verdict":1}'),
        groq_reply('{"classifications":[{"statement":"A is blue.","reason":"explicit","attributed":1}]}'),
        groq_reply('{"statements":["A is blue."]}'),
        groq_reply('{"statements":[{"statement":"A is blue.","reason":"explicit","verdict":1}]}'),
        groq_reply('{"question":"What color is A?","noncommittal":0}'),
    ])
    monkeypatch.setattr(httpx, "post", post)
    scores = ragas_adapter.evaluate_sample(
        question="What color is A?", answer="A is blue.", reference_answer="A is blue.",
        retrieved_contexts=["A is blue."], embed_fn=lambda texts: [[1.0, 0.0] for _ in texts],
        strictness=1,
    )
    assert not scores.metric_errors
    assert scores.scored_count == 4 and scores.faithfulness == scores.answer_relevancy == 1.0
    assert post.call_count == 5
    for call in post.call_args_list:
        assert call.kwargs["json"]["model"] == "openai/gpt-oss-120b"
        assert "json" in call.kwargs["json"]["messages"][0]["content"].lower()
        assert call.kwargs["json"]["response_format"] == {"type": "json_object"}


def test_exhausted_rewrite_quota_is_retryable(config: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    from app.retrieval.query_rewriter import rewrite_query

    post = Mock(return_value=response(429, {}))
    monkeypatch.setattr(httpx, "post", post)
    with pytest.raises(LLMError, match="429"):
        rewrite_query("question", chunks=[], retrieval_grading=None, llm_relevance=None)
    assert post.call_count == 2


def test_unavailable_groq_model_can_fail_over(config: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    config.llm_fallback_provider = "gemini"
    post = Mock(side_effect=[response(400, {"error": {"code": "model_decommissioned"}}),
                             gemini_reply()])
    monkeypatch.setattr(httpx, "post", post)
    assert llm.get_llm_client("ragas").complete("JSON") == '{"score": 1}'
    assert post.call_count == 2


def test_configured_concurrency_allows_two_calls(config: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    config.llm_max_concurrency = 2
    barrier = threading.Barrier(2, timeout=3)

    def send(*args: object, **kwargs: object) -> httpx.Response:
        barrier.wait()
        return groq_reply("{}")

    monkeypatch.setattr(httpx, "post", send)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(llm.get_llm_client("generation").complete, "a")
        other = pool.submit(llm.get_llm_client("ragas").complete, "b")
        assert first.result() == other.result() == "{}"


def test_evaluation_cooldown_longer_than_timeout_respects_retry_after_and_fallback(
    config: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.generation.rate_limit import evaluation_wait_budget

    config.llm_fallback_provider = "gemini"
    now = [0.0]
    limiter = ProviderLimiter(
        min_interval_seconds=0, clock_fn=lambda: now[0],
        sleep_fn=lambda _: pytest.fail("evaluation blocked past its timeout"),
    )
    monkeypatch.setitem(llm._limiters, "groq", limiter)
    post = Mock(side_effect=[
        response(429, {}, **{"Retry-After": "3600"}), gemini_reply(), gemini_reply(),
        groq_reply('{"score": 1}'),
    ])
    monkeypatch.setattr(httpx, "post", post)
    with evaluation_wait_budget(300):
        assert llm.get_llm_client("verification").complete("JSON") == '{"score": 1}'
        adapter = ReGenRAGLlmAdapter(llm.get_llm_client("ragas"))
        asyncio.run(adapter.generate("JSON"))
        assert ["googleapis.com" in call.args[0] for call in post.call_args_list] == [False, True, True]
        config.llm_fallback_provider = ""
        with pytest.raises(LLMError, match="429"):
            llm.get_llm_client("ragas").complete("JSON")
        assert post.call_count == 3
        now[0] = 3601.0
        assert llm.get_llm_client("ragas").complete("JSON") == '{"score": 1}'
        assert post.call_count == 4


def test_evaluation_fallback_uses_only_unspent_attempts_on_cooldown(
    config: Settings, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.generation.rate_limit import evaluation_wait_budget

    config.llm_fallback_provider = "gemini"
    config.llm_max_retries = 2
    post = Mock(side_effect=[
        response(429, {}, **{"Retry-After": "3600"}), response(503, {}), gemini_reply(),
        response(503, {}), response(503, {}), response(503, {}),
    ])
    monkeypatch.setattr(httpx, "post", post)
    client = llm.get_llm_client("ragas")
    with evaluation_wait_budget(300):
        assert client.complete("JSON") == '{"score": 1}'
        assert post.call_count == 3  # One Groq request and two Gemini attempts.
        with pytest.raises(LLMError, match="503"):
            client.complete("JSON")
    assert post.call_count == 6
    assert all("googleapis.com" in call.args[0] for call in post.call_args_list[1:])
