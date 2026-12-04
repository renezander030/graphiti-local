"""Exercise the real pinned core and OpenAI SDK over a deterministic HTTP transport.

No paid inference is implied: these tests prove the documented wire protocol,
score association and failure behavior with controlled provider answers.
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from graphiti_core.prompts.models import Message
from pydantic import BaseModel

from kg_mcp.config import Settings, load_config
from kg_mcp.runtime import build_llm, build_reranker


class Answer(BaseModel):
    name: str


def completion(content, *, reason="stop", refusal=None, logprobs=None):
    return {
        "id": "chatcmpl-test", "object": "chat.completion", "created": 0,
        "model": "gpt-6-luna", "choices": [{
            "index": 0, "finish_reason": reason, "logprobs": logprobs,
            "message": {"role": "assistant", "content": content, "refusal": refusal},
        }],
    }


def response(content):
    return {
        "id": "resp_test", "object": "response", "created_at": 0,
        "model": "gpt-6-luna", "status": "completed",
        "parallel_tool_calls": False, "tool_choice": "auto", "tools": [],
        "output": [{
            "type": "message", "id": "msg_test", "role": "assistant", "status": "completed",
            "content": [{"type": "output_text", "text": content, "annotations": []}],
        }],
    }


async def transport(client, handler):
    await client._client.aclose()
    client._client = httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.parametrize("filename", [None, "falkordb", "neo4j", "ladybug"])
def test_extraction_defaults_leave_retiring_model(filename, monkeypatch):
    monkeypatch.delenv("KG_LLM_MODEL", raising=False)
    settings = Settings() if filename is None else load_config(
        Path(__file__).resolve().parents[1] / "config" / f"{filename}.example.yaml"
    )
    assert settings.llm.model == "gpt-6-luna"


@pytest.mark.parametrize("mode,structured", [("chat", True), ("responses", True),
                                            ("responses", False)])
async def test_default_extraction_sends_compatible_request_and_keeps_budget(mode, structured):
    settings = Settings.model_validate({"llm": {
        "model": Settings().llm.model, "api_key": "test", "api_mode": mode,
        "temperature": 0.3, "max_tokens": 60,
    }})
    llm = build_llm(settings)
    seen = []

    def handle(request):
        body = json.loads(request.content)
        seen.append(body)
        assert body["model"] == "gpt-6-luna"
        assert "temperature" not in body
        assert body["prompt_cache_options"] == {"mode": "explicit"}
        if mode == "responses" and structured:
            assert request.url.path.endswith("/responses")
            assert body["max_output_tokens"] == 60
            assert body["reasoning"] == {"effort": "none"}
            assert body["text"]["format"]["schema"]["required"] == ["name"]
            return httpx.Response(200, json=response('{"name":"Ada"}'))
        assert request.url.path.endswith("/chat/completions")
        assert body["max_completion_tokens"] == 60
        assert "max_tokens" not in body
        assert body["reasoning_effort"] == "none"
        if structured:
            assert body["response_format"]["json_schema"]["schema"]["required"] == ["name"]
        return httpx.Response(200, json=completion('{"name":"Ada"}'))

    await transport(llm.client, handle)
    messages = [Message(role="user", content="Ada works here.")]
    try:
        result = await llm.generate_response(
            messages, response_model=Answer if structured else None, max_tokens=500,
        )
        assert result == {"name": "Ada"}
        assert len(seen) == 1
        assert len(messages) == 1
    finally:
        await llm.client.close()


async def test_explicit_local_extraction_keeps_its_request():
    llm = build_llm(Settings.model_validate({"llm": {
        "model": "local-model", "api_mode": "chat", "api_key": "test", "temperature": 0.3,
    }}))

    def handle(request):
        body = json.loads(request.content)
        assert body["model"] == "local-model"
        assert body["max_tokens"] == 4096
        assert body["temperature"] == 0.3
        assert {
            "reasoning_effort", "prompt_cache_options", "max_completion_tokens",
        }.isdisjoint(body)
        return httpx.Response(200, json=completion('{"name":"Ada"}'))

    await transport(llm.client, handle)
    try:
        assert await llm.generate_response([Message(role="user", content="Ada")]) == {"name": "Ada"}
    finally:
        await llm.client.close()


@pytest.mark.parametrize("mode", ["chat", "responses"])
async def test_luna_truncation_stays_one_request(mode):
    from kg_mcp.runtime import OutputTruncatedError

    llm = build_llm(Settings.model_validate({"llm": {
        "model": Settings().llm.model, "api_key": "test", "api_mode": mode, "max_tokens": 60,
    }}))
    seen = []

    def handle(request):
        seen.append(request)
        if mode == "chat":
            body = completion('{"name":"Ad', reason="length")
        else:
            body = response('{"name":"Ad')
            body["status"] = "incomplete"
            body["incomplete_details"] = {"reason": "max_output_tokens"}
        return httpx.Response(200, json=body)

    await transport(llm.client, handle)
    try:
        with pytest.raises(OutputTruncatedError, match=r"\(60\)"):
            await llm.generate_response(
                [Message(role="user", content="Ada")], response_model=Answer,
            )
        assert len(seen) == 1
    finally:
        await llm.client.close()


def reranker(model=""):
    return build_reranker(Settings.model_validate({"reranker": {
        "provider": "openai", "api_key": "test", "model": model,
    }}))


async def test_default_reranker_orders_distinct_scores_and_keeps_duplicate_passages():
    ranker = reranker()
    seen = []

    def handle(request):
        body = json.loads(request.content)
        seen.append(body)
        assert body["model"] == "gpt-6-luna"
        assert body["reasoning_effort"] == "none"
        assert body["max_completion_tokens"] == 16
        assert body["prompt_cache_options"] == {"mode": "explicit"}
        assert {
            "temperature", "max_tokens", "logprobs", "logit_bias", "top_logprobs",
        }.isdisjoint(body)
        passage = body["messages"][-1]["content"].split("Passage: ", 1)[1]
        return httpx.Response(200, json=completion({"a": "20", "b": "87.5", "c": "60"}[passage]))

    await transport(ranker.client, handle)
    try:
        assert await ranker.rank("query", ["a", "b", "c", "b"]) == [
            ("b", 0.875), ("b", 0.875), ("c", 0.6), ("a", 0.2),
        ]
        assert len(seen) == 4
        assert await ranker.rank("query", []) == []
        assert len(seen) == 4
    finally:
        await ranker.client.close()


@pytest.mark.parametrize("content,reason,refusal", [
    (None, "stop", None), ("", "stop", None), ("true", "stop", None),
    ("101", "stop", None), ("-1", "stop", None), ("NaN", "stop", None),
    ("score: 90", "stop", None), ("90/100", "stop", None),
    ("90", "length", None), ("90", "stop", "refused"),
])
async def test_bad_or_incomplete_scores_are_explicit_errors(content, reason, refusal):
    ranker = reranker()
    await transport(ranker.client, lambda _: httpx.Response(
        200, json=completion(content, reason=reason, refusal=refusal),
    ))
    try:
        with pytest.raises(ValueError, match="complete relevance score"):
            await ranker.rank("query", ["a"])
    finally:
        await ranker.client.close()


async def test_explicit_legacy_reranker_keeps_logprob_protocol():
    ranker = reranker("legacy-model")

    def handle(request):
        body = json.loads(request.content)
        assert body["model"] == "legacy-model"
        assert body["max_tokens"] == 1
        assert body["logprobs"] is True
        assert "max_completion_tokens" not in body
        return httpx.Response(200, json=completion("True", logprobs={"content": [{
            "token": "True", "logprob": -0.1, "bytes": None, "top_logprobs": [{
                "token": "True", "logprob": -0.1, "bytes": None,
            }],
        }]}))

    await transport(ranker.client, handle)
    try:
        assert (await ranker.rank("query", ["a"]))[0][1] == pytest.approx(0.904837418)
    finally:
        await ranker.client.close()


async def test_reranker_rate_limit_keeps_core_error_contract():
    from graphiti_core.llm_client.errors import RateLimitError

    ranker = reranker()
    ranker.client.max_retries = 0
    await transport(ranker.client, lambda _: httpx.Response(
        429, json={"error": {"message": "rate limited", "type": "rate_limit_error"}},
    ))
    try:
        with pytest.raises(RateLimitError):
            await ranker.rank("query", ["a"])
    finally:
        await ranker.client.close()
