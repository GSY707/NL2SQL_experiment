"""DeepSeek provider implementation (OpenAI-compatible SDK)."""

from openai import OpenAI

from ..llm_models import LLMResponse, LLMUsage
from .base import BaseProvider


class DeepSeekProvider(BaseProvider):
    """Calls the DeepSeek API using the OpenAI SDK."""

    def __init__(self, api_key: str):
        if not api_key:
            raise ValueError("DeepSeek key not found or client init failed")
        self._client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")

    def call(self, messages: list[dict], temperature: float, tools=None) -> LLMResponse:
        kwargs = {
            "model": "deepseek-chat",
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools

        response = self._client.chat.completions.create(**kwargs)

        usage = LLMUsage()
        if response.usage:
            usage.prompt_tokens = response.usage.prompt_tokens or 0
            usage.completion_tokens = response.usage.completion_tokens or 0

        return LLMResponse(
            text=response.choices[0].message.content or "",
            usage=usage,
        )
