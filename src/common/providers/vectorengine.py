"""VectorEngine provider implementation (REST API, OpenAI proxy)."""

import requests

from ..llm_models import LLMResponse, LLMUsage
from .base import BaseProvider


class VectorEngineProvider(BaseProvider):
    """Calls the VectorEngine REST API."""

    def __init__(self, api_key: str, model_name: str):
        if not api_key:
            raise ValueError("VectorEngine key not found in keys.yaml")
        self._api_key = api_key
        self._model_name = model_name

    def call(self, messages: list[dict], temperature: float, tools=None) -> LLMResponse:
        url = "https://api.vectorengine.ai/v1/responses"

        payload = {
            "model": self._model_name,
            "input": messages,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {
            'Accept': 'application/json',
            'Authorization': f'Bearer {self._api_key}',
            'Content-Type': 'application/json',
        }

        response = requests.post(url, headers=headers, json=payload, timeout=120)
        response.raise_for_status()
        res_json = response.json()

        text = res_json['output'][0]['content'][0]['text']
        api_usage = res_json.get('usage', {})

        return LLMResponse(
            text=text,
            usage=LLMUsage(
                prompt_tokens=api_usage.get('input_tokens', 0),
                completion_tokens=api_usage.get('output_tokens', 0),
            ),
        )
