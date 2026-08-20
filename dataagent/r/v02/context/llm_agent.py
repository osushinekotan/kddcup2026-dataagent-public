from __future__ import annotations

import asyncio
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic_ai import Agent
from pydantic_ai.messages import ImageUrl, TextContent, UserContent
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.providers.openai import OpenAIProvider, create_async_http_client
from pydantic_ai.settings import ModelSettings


class EndpointModelConfig(Protocol):
    base_url: str
    api_key: str
    model_name: str

    def extra_body(self) -> dict[str, object]: ...


@dataclass(frozen=True)
class PlainEndpointModelConfig:
    base_url: str
    api_key: str
    model_name: str

    def extra_body(self) -> dict[str, object]:
        if "openrouter.ai" in self.base_url.lower():
            return {}
        return {"chat_template_kwargs": {"enable_thinking": False}}


def text_content(text: str) -> TextContent:
    return TextContent(content=text)


def image_url_content(url: str) -> ImageUrl:
    return ImageUrl(url=url)


def agentic_completion_sync(
    model_config: EndpointModelConfig,
    *,
    content: str | Sequence[UserContent],
    system_prompt: str | None = None,
    seed: int = 1024,
    max_tokens: int | None = None,
    timeout_seconds: float | None = None,
    fallback: str = "(no visible text)",
) -> str:
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            agent = _build_text_agent(
                model_config,
                system_prompt=system_prompt,
                seed=seed,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
            )
            result = agent.run_sync(content)
            return (result.output or "").strip() or fallback
        except Exception as error:
            last_error = error
            if attempt < 2:
                time.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"agentic model request failed: {_short_error_message(last_error)}") from last_error


async def agentic_completion_async(
    model_config: EndpointModelConfig,
    *,
    content: str | Sequence[UserContent],
    system_prompt: str | None = None,
    seed: int = 1024,
    max_tokens: int | None = None,
    timeout_seconds: float | None = None,
    fallback: str = "(no visible answer)",
) -> str:
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            agent = _build_text_agent(
                model_config,
                system_prompt=system_prompt,
                seed=seed,
                max_tokens=max_tokens,
                timeout_seconds=timeout_seconds,
            )
            result = await agent.run(content)
            return (result.output or "").strip() or fallback
        except Exception as error:
            last_error = error
            if attempt < 2:
                await asyncio.sleep(2.0 * (attempt + 1))
    raise RuntimeError(f"agentic model request failed: {_short_error_message(last_error)}") from last_error


def _build_text_agent(
    model_config: EndpointModelConfig,
    *,
    system_prompt: str | None,
    seed: int,
    max_tokens: int | None,
    timeout_seconds: float | None,
) -> Any:
    model = _build_model(
        model_config,
        seed=seed,
        max_tokens=max_tokens,
        timeout_seconds=timeout_seconds,
    )
    return Agent(
        model,
        output_type=str,
        system_prompt=(system_prompt,) if system_prompt else (),
        retries=1,
    )


def _build_model(
    model_config: EndpointModelConfig,
    *,
    seed: int,
    max_tokens: int | None,
    timeout_seconds: float | None,
) -> OpenAIChatModel:
    http_client = (
        create_async_http_client(timeout=max(1, int(timeout_seconds))) if timeout_seconds is not None else None
    )
    provider = OpenAIProvider(base_url=model_config.base_url, api_key=model_config.api_key, http_client=http_client)
    settings: ModelSettings = {
        "temperature": 0.0,
        "seed": seed,
    }
    if max_tokens is not None:
        settings["max_tokens"] = max_tokens
    extra_body = model_config.extra_body()
    if extra_body:
        settings["extra_body"] = extra_body
    return OpenAIChatModel(model_config.model_name, provider=provider, settings=settings)


def _short_error_message(error: BaseException | None) -> str:
    if error is None:
        return "unknown error"
    text = str(error).strip()
    return text[:500] if text else type(error).__name__
