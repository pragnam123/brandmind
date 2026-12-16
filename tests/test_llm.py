"""Tests for LLMClient interface, FakeLLM, and OpenAICompatibleLLMClient."""

import asyncio
import json

import httpx
import pytest

from brandmind.config import Settings
from brandmind.llm import (
    FakeLLMClient,
    LLMError,
    LLMMessage,
    OpenAICompatibleLLMClient,
    build_llm_client,
)


@pytest.mark.asyncio
async def test_fake_llm_is_deterministic() -> None:
    client = FakeLLMClient()
    r1 = await client.generate([LLMMessage(role="user", content="launch campaign")])
    r2 = await client.generate([LLMMessage(role="user", content="launch campaign")])
    assert r1.content == r2.content
    assert r1.input_tokens > 0
    assert r1.output_tokens > 0


def test_build_llm_client_respects_env_and_demo_mode() -> None:
    demo_client = build_llm_client(Settings(demo_mode=True, llm_api_key="sk-test", llm_model="gpt-x"))
    assert isinstance(demo_client, FakeLLMClient)

    live_client = build_llm_client(
        Settings(
            demo_mode=False,
            llm_base_url="https://example.invalid/v1",
            llm_api_key="sk-test",
            llm_model="custom-model",
        )
    )
    assert isinstance(live_client, OpenAICompatibleLLMClient)
    assert live_client.model == "custom-model"


def _client(handler, **kwargs) -> OpenAICompatibleLLMClient:
    return OpenAICompatibleLLMClient(
        "https://llm.test/v1",
        "first",
        fallback_models=["second"],
        retry_delay=0,
        transport=httpx.MockTransport(handler),
        **kwargs,
    )


@pytest.mark.asyncio
async def test_busy_model_falls_back_and_no_key_sends_no_header() -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        seen.append(model)
        assert "authorization" not in request.headers
        if model == "first":
            return httpx.Response(429)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Hello"}}]})

    resp = await _client(handler).generate([LLMMessage("user", "hi")])
    assert (resp.content, resp.model, seen) == ("Hello", "second", ["first", "first", "second"])


@pytest.mark.asyncio
async def test_rejected_key_stops_at_once_without_leaking_it() -> None:
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(1)
        return httpx.Response(401)

    with pytest.raises(LLMError) as err:
        await _client(handler, api_key="secret-key").generate([LLMMessage("user", "hi")])
    assert len(seen) == 1
    assert "secret-key" not in str(err.value)


@pytest.mark.asyncio
async def test_hanging_model_is_abandoned_once_and_the_next_one_answers() -> None:
    seen = []

    async def handler(request: httpx.Request) -> httpx.Response:
        model = json.loads(request.content)["model"]
        seen.append(model)
        if model == "first":
            await asyncio.sleep(30)
        return httpx.Response(200, json={"choices": [{"message": {"content": "Hello"}}]})

    resp = await _client(handler, timeout=0.05).generate([LLMMessage("user", "hi")])
    assert (resp.model, seen) == ("second", ["first", "second"])
