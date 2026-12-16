"""LLMClient interface with OpenAI-compatible and deterministic FakeLLM implementations."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

import httpx

from brandmind.config import Settings


@dataclass
class LLMMessage:
    role: str
    content: str


@dataclass
class LLMResponse:
    content: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    raw: dict[str, Any] = field(default_factory=dict)


class LLMClient(ABC):
    """Abstract interface for all LLM backends."""

    @abstractmethod
    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 800,
    ) -> LLMResponse:
        """Generate a completion from chat messages."""


logger = logging.getLogger("brandmind.llm")


class LLMError(RuntimeError):
    """Raised when no configured model could answer. Never contains the API key."""


class OpenAICompatibleLLMClient(LLMClient):
    """Any OpenAI-compatible chat endpoint. The API key is optional for free endpoints."""

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str = "",
        fallback_models: list[str] | None = None,
        timeout: float = 60.0,
        retry_delay: float = 5.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not base_url or not model:
            raise ValueError("LLM_BASE_URL and LLM_MODEL must be configured.")
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.models = [model, *(fallback_models or [])]
        self.timeout = timeout
        self.retry_delay = retry_delay
        self.transport = transport

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 3000,
    ) -> LLMResponse:
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        failures: list[str] = []
        async with httpx.AsyncClient(
            timeout=self.timeout, headers=headers, transport=self.transport
        ) as client:
            for model in self.models:
                for attempt in range(2):
                    payload = {
                        "model": model,
                        "messages": [{"role": m.role, "content": m.content} for m in messages],
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    try:
                        # A deadline for the whole reply: httpx timeouts restart with every byte,
                        # so a gateway that sends keep-alive bytes could otherwise hang forever.
                        async with asyncio.timeout(self.timeout):
                            resp = await client.post(
                                f"{self.base_url}/chat/completions", json=payload
                            )
                    except (TimeoutError, httpx.TimeoutException):
                        self._note(failures, f"{model}: no reply within {self.timeout:.0f}s")
                        break
                    except httpx.TransportError as exc:
                        self._note(failures, f"{model}: {type(exc).__name__}")
                        continue
                    if resp.status_code in {401, 403}:
                        raise LLMError(f"Model endpoint refused the request (HTTP {resp.status_code}).")
                    if resp.is_success:
                        parsed = self._parse(resp, model)
                        if parsed is not None:
                            return parsed
                        self._note(failures, f"{model}: empty reply")
                        continue
                    self._note(failures, f"{model}: HTTP {resp.status_code}")
                    if resp.status_code == 404:
                        break
                    if attempt == 0:
                        await asyncio.sleep(self.retry_delay)
        raise LLMError("No model could answer. " + "; ".join(failures))

    @staticmethod
    def _note(failures: list[str], reason: str) -> None:
        failures.append(reason)
        logger.warning("Model call failed: %s", reason)

    @staticmethod
    def _parse(resp: httpx.Response, model: str) -> LLMResponse | None:
        try:
            data = resp.json()
            content = (data["choices"][0]["message"].get("content") or "").strip()
        except (ValueError, KeyError, IndexError, TypeError, AttributeError):
            return None
        if not content:
            return None
        usage = data.get("usage") or {}
        return LLMResponse(
            content=content,
            model=data.get("model") or model,
            input_tokens=int(usage.get("prompt_tokens") or 0),
            output_tokens=int(usage.get("completion_tokens") or 0),
            raw=data,
        )


class FakeLLMClient(LLMClient):
    """Deterministic local LLM used by all tests and DEMO_MODE=true."""

    def __init__(self, model_label: str = "fake-llm-deterministic") -> None:
        self.model_label = model_label

    async def generate(
        self,
        messages: list[LLMMessage],
        *,
        temperature: float = 0.2,
        max_tokens: int = 800,
    ) -> LLMResponse:
        last = messages[-1].content if messages else ""
        digest = hashlib.sha256(last.encode("utf-8")).hexdigest()[:8]
        reply = json.dumps(
            {
                "mode": "deterministic_fake_llm",
                "prompt_hash": digest,
                "summary": f"Processed {len(last)} chars deterministically.",
            }
        )
        in_tok = max(1, sum(len(m.content) for m in messages) // 4)
        out_tok = max(1, len(reply) // 4)
        return LLMResponse(
            content=reply,
            model=self.model_label,
            input_tokens=in_tok,
            output_tokens=out_tok,
        )


def build_llm_client(settings: Settings) -> LLMClient:
    """Return the offline fake in demo mode, otherwise the configured real model."""
    if settings.demo_mode:
        return FakeLLMClient()
    return OpenAICompatibleLLMClient(
        base_url=settings.llm_base_url,
        model=settings.llm_model,
        api_key=settings.llm_api_key,
        fallback_models=[m.strip() for m in settings.llm_fallback_models.split(",") if m.strip()],
        timeout=settings.llm_timeout_seconds,
    )
