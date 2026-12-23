"""Async model clients and exact accounting for completed requests."""

import asyncio
import inspect
import json
import re
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any, Literal, Protocol

from openai import APIConnectionError, APIStatusError, AsyncOpenAI, BadRequestError
from pydantic import BaseModel
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential_jitter

from scholartree.config import Settings
from scholartree.resilience import CircuitBreaker, CircuitOpenError

Messages = list[dict[str, str]]
JSON_OBJECT = {"type": "json_object"}
DISABLED_THINKING = {"thinking": {"type": "disabled"}}


def supports_thinking_control(base_url: str, model: str) -> bool:
    base_url, model = base_url.casefold(), model.casefold()
    return (
        "moonshot" in base_url
        or model.startswith(("kimi-k2", "kimi-thinking"))
        or model in {"deepseek-flash", "deepseek-v4-flash", "deepseek-v4-pro"}
    )


class LLMResponse(BaseModel):
    content: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    model: str


class AsyncLLMClient(Protocol):
    async def acomplete(
        self,
        messages: Messages,
        *,
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse: ...


def _estimate(messages: Messages, content: str, model: str) -> LLMResponse:
    prompt = max(1, sum(len(message["content"]) for message in messages) // 4)
    completion = max(1, len(content) // 4)
    return LLMResponse(
        content=content,
        model=model,
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
    )


def _with_usage(messages: Messages, content: str, model: str, usage: Any) -> LLMResponse:
    if usage is None:
        return _estimate(messages, content, model)
    return LLMResponse(
        content=content,
        model=model,
        prompt_tokens=usage.prompt_tokens,
        completion_tokens=usage.completion_tokens,
        total_tokens=usage.total_tokens,
    )


def _is_transient(error: BaseException) -> bool:
    return isinstance(error, APIConnectionError) or (
        isinstance(error, APIStatusError)
        and (error.status_code in {408, 409, 429} or error.status_code >= 500)
    )


class OpenAICompatibleClient:
    def __init__(
        self,
        settings: Settings | None = None,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        disable_thinking: bool = True,
        thinking: Literal["enabled", "disabled"] | None = None,
    ) -> None:
        if api_key is None:
            settings = settings or Settings()
            api_key = settings.openai_api_key.get_secret_value() if settings.openai_api_key else ""
            base_url = base_url or settings.openai_base_url
            model = model or settings.llm_model
        if not api_key.strip():
            raise ValueError("Set OPENAI_API_KEY or select offline mock mode.")
        self.model = model or Settings().llm_model
        self._base_url = base_url or ""
        self._thinking = thinking or ("disabled" if disable_thinking else None)
        self._omit_thinking = False
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url, max_retries=0)
        self._omit_temperature = False
        self._omit_response_format = False
        self._omit_stream_options = False
        self._breaker = CircuitBreaker(
            "llm", failure_threshold=3, base_cooldown=15.0, max_cooldown=120.0
        )

    @contextmanager
    def _guard_completion(self) -> Iterator[None]:
        # Count one outcome across SDK retries and same-endpoint compatibility fallbacks.
        if not self._breaker.allow_request():
            raise CircuitOpenError("LLM endpoint circuit breaker is open; failing fast.")
        try:
            yield
        except BaseException as exc:
            if _is_transient(exc):
                self._breaker.record_failure()
            else:
                self._breaker.release_probe()
            raise
        else:
            self._breaker.record_success()

    def _should_send_thinking(self) -> bool:
        return (
            self._thinking is not None
            and not self._omit_thinking
            and supports_thinking_control(self._base_url, self.model)
        )

    @retry(
        retry=retry_if_exception(_is_transient),
        stop=stop_after_attempt(4),
        wait=wait_exponential_jitter(multiplier=0.5, max=4.0, jitter=0.5),
        reraise=True,
    )
    async def _create_completion(
        self,
        messages: Messages,
        *,
        temperature: float,
        response_format: dict[str, Any] | None,
        stream: bool = False,
    ) -> Any:
        while True:
            kwargs: dict[str, Any] = {"model": self.model, "messages": messages}
            if not self._omit_temperature:
                kwargs["temperature"] = temperature
            if response_format is not None and not self._omit_response_format:
                kwargs["response_format"] = response_format
            if self._should_send_thinking():
                kwargs["extra_body"] = {"thinking": {"type": self._thinking}}
            if stream:
                kwargs["stream"] = True
                if not self._omit_stream_options:
                    kwargs["stream_options"] = {"include_usage": True}
            try:
                return await self._client.chat.completions.create(**kwargs)
            except BadRequestError as exc:
                detail = str(exc).casefold()
                if "stream_options" in kwargs and any(
                    term in detail for term in ("stream_options", "stream options", "include_usage")
                ):
                    self._omit_stream_options = True
                    continue
                changed = False
                if "temperature" in kwargs and "temperature" in detail:
                    self._omit_temperature = True
                    changed = True
                if "response_format" in kwargs and "response_format" in detail:
                    self._omit_response_format = True
                    changed = True
                if "extra_body" in kwargs and (
                    not changed or any(term in detail for term in ("thinking", "extra", "unknown"))
                ):
                    self._omit_thinking = True
                    changed = True
                if not changed and ("temperature" in kwargs or "response_format" in kwargs):
                    if "temperature" in kwargs:
                        self._omit_temperature = True
                    if "response_format" in kwargs:
                        self._omit_response_format = True
                    changed = True
                if not changed:
                    raise

    async def acomplete(
        self,
        messages: Messages,
        *,
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        with self._guard_completion():
            return await self._complete(messages, temperature, response_format)

    async def _complete(
        self, messages: Messages, temperature: float, response_format: dict[str, Any] | None
    ) -> LLMResponse:
        response = await self._create_completion(
            messages, temperature=temperature, response_format=response_format
        )
        content = (response.choices[0].message.content or "") if response.choices else ""
        return _with_usage(messages, content, response.model, response.usage)

    async def astream_complete(
        self,
        messages: Messages,
        *,
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        with self._guard_completion():
            return await self._stream_complete(messages, temperature, response_format, on_delta)

    async def _stream_complete(
        self,
        messages: Messages,
        temperature: float,
        response_format: dict[str, Any] | None,
        on_delta: Callable[[str], None] | None,
    ) -> LLMResponse:
        try:
            stream = await self._create_completion(
                messages, temperature=temperature, response_format=response_format, stream=True
            )
        except BadRequestError as exc:
            if not re.search(r"\bstream(?:ing)?\b", str(exc), re.I):
                raise
        else:
            parts: list[str] = []
            model, usage = self.model, None
            received_chunk = False
            # Retry setup only. Replaying a partial stream would duplicate emitted text.
            async with stream:
                async for chunk in stream:
                    received_chunk = True
                    model = getattr(chunk, "model", None) or model
                    if (chunk_usage := getattr(chunk, "usage", None)) is not None:
                        usage = chunk_usage
                    choices = getattr(chunk, "choices", None)
                    if not choices or not (text := getattr(choices[0].delta, "content", None)):
                        continue
                    parts.append(text)
                    if on_delta is not None:
                        on_delta(text)
            if received_chunk:
                return _with_usage(messages, "".join(parts), model, usage)

        response = await self._complete(messages, temperature, response_format)
        if on_delta is not None and response.content:
            on_delta(response.content)
        return response

    async def aclose(self) -> None:
        await self._client.close()


class ScriptedMockLLMClient:
    def __init__(
        self,
        callback: Callable[[Messages], str | dict[str, Any] | Awaitable[str | dict[str, Any]]]
        | None = None,
        *,
        simulate_invalid_action: bool = False,
    ) -> None:
        self.callback = callback
        self.simulate_invalid_action = simulate_invalid_action

    async def acomplete(
        self,
        messages: Messages,
        *,
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        if self.callback is None:
            from ._mock import mock_completion

            result = mock_completion(messages, self.simulate_invalid_action)
        else:
            result = self.callback(messages)
            if inspect.isawaitable(result):
                result = await result
        content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False)
        return _estimate(messages, content, "scholartree-mock")

    async def astream_complete(
        self,
        messages: Messages,
        *,
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        response = await self.acomplete(
            messages, temperature=temperature, response_format=response_format
        )
        if on_delta is not None:
            for start in range(0, len(response.content), 50):
                on_delta(response.content[start : start + 50])
                await asyncio.sleep(0)
        return response


class UsageTrackingClient:
    """Wrap a client for one graph step, including any parallel calls and retries."""

    def __init__(self, client: AsyncLLMClient) -> None:
        self.client = client
        self.usage = {"total_tokens": 0, "prompt_tokens": 0, "completion_tokens": 0}

    async def acomplete(
        self,
        messages: Messages,
        *,
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
    ) -> LLMResponse:
        response = await self.client.acomplete(
            messages, temperature=temperature, response_format=response_format
        )
        return self._track(response)

    async def astream_complete(
        self,
        messages: Messages,
        *,
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
        on_delta: Callable[[str], None] | None = None,
    ) -> LLMResponse:
        complete = getattr(self.client, "astream_complete", None)
        if complete is None:
            return await self.acomplete(
                messages, temperature=temperature, response_format=response_format
            )
        response = await complete(
            messages, temperature=temperature, response_format=response_format, on_delta=on_delta
        )
        return self._track(response)

    def _track(self, response: LLMResponse) -> LLMResponse:
        for key in self.usage:
            self.usage[key] += getattr(response, key)
        return response


@asynccontextmanager
async def use_client(client: AsyncLLMClient | None) -> AsyncIterator[AsyncLLMClient]:
    if client is not None:
        yield client
        return
    owned = OpenAICompatibleClient()
    try:
        yield owned
    finally:
        await owned.aclose()
