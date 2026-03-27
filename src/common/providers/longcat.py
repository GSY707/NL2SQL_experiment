"""LongCat provider implementation (OpenAI-compatible SDK)."""

from openai import OpenAI

from ..llm_models import LLMResponse, LLMUsage
from .base import BaseProvider


class LongCatProvider(BaseProvider):
    """Calls the LongCat API using the OpenAI SDK.  Supports reasoning mode for Thinking models."""

    def __init__(self, api_key: str, model_name: str):
        if not api_key:
            raise ValueError("LongCat key not found or client init failed")
        self._client = OpenAI(api_key=api_key, base_url="https://api.longcat.chat/openai/v1")
        self._model_name = model_name

    def call(self, messages: list[dict], temperature: float, tools=None) -> LLMResponse:
        kwargs = {
            "model": self._model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 4000,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        # Enable reasoning for Thinking models
        if "thinking" in self._model_name.lower():
            kwargs["extra_body"] = {"reasoning": {"effort": "low"}}

        response = self._client.chat.completions.create(**kwargs)

        usage = LLMUsage()
        if response.usage:
            usage.prompt_tokens = response.usage.prompt_tokens or 0
            usage.completion_tokens = response.usage.completion_tokens or 0

        return LLMResponse(
            text=response.choices[0].message.content or "",
            usage=usage,
        )
