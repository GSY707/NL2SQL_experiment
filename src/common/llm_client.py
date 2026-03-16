import os
import logging
import requests
import yaml
from dataclasses import dataclass, field

from google import genai
from google.genai import types
from openai import OpenAI

logger = logging.getLogger(__name__)


@dataclass
class LLMUsage:
    """Token usage from a single LLM call."""
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass
class LLMResponse:
    """Response from an LLM call carrying text and token usage."""
    text: str
    usage: LLMUsage = field(default_factory=LLMUsage)

    def __str__(self):
        return self.text


class UnifiedLLMClient:
    """
    Unified LLM client supporting multiple providers:
      - DeepSeek   (OpenAI SDK, base_url=deepseek)
      - LongCat    (OpenAI SDK, base_url=longcat)
      - Gemini     (google-genai SDK, Vertex AI)
      - VectorEngine (REST API, OpenAI proxy)
    """

    def __init__(self, model_name="gpt-4o-mini", config=None):
        self.model_name = model_name
        self.config = config or {}
        self.last_usage = LLMUsage()
        self._load_keys()
        self._init_clients()

    def _load_keys(self):
        base_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.join(base_dir, "../../")
        key_path = os.path.join(project_root, "keys.yaml")

        if os.path.exists(key_path):
            with open(key_path, 'r', encoding='utf-8') as f:
                data = yaml.safe_load(f)
                keys = data.get('api_keys', {})
                self.vectorengine_key = keys.get('vectorengine')
                self.vertex_custom_key = keys.get('vertex_custom')
                self.deepseek_key = keys.get('deepseek_direct')
                self.longcat_key = keys.get('longcat')
        else:
            logger.warning("keys.yaml not found.")
            self.vectorengine_key = None
            self.vertex_custom_key = None
            self.deepseek_key = None
            self.longcat_key = None

    def _init_clients(self):
        """Initialize OpenAI-compatible clients for relevant providers."""
        model_lower = self.model_name.lower()

        # DeepSeek client
        if "deepseek" in model_lower and self.deepseek_key:
            self.deepseek_client = OpenAI(
                api_key=self.deepseek_key,
                base_url="https://api.deepseek.com"
            )
        else:
            self.deepseek_client = None

        # LongCat client
        if "longcat" in model_lower and self.longcat_key:
            self.longcat_client = OpenAI(
                api_key=self.longcat_key,
                base_url="https://api.longcat.chat/openai/v1"
            )
        else:
            self.longcat_client = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> LLMResponse:
        """
        Generate response from system + user prompts.
        Returns LLMResponse with text and token usage.
        """
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        return self._call_internal(messages, temperature)

    def call_chat(self, messages, temperature=0.7, tools=None) -> str:
        """
        Unified chat method returning plain text.
        Backward-compatible for Agent strategy and Vanna.
        Token usage is stored in self.last_usage after each call.
        """
        result = self._call_internal(messages, temperature, tools)
        return result.text

    # ------------------------------------------------------------------
    # Internal routing
    # ------------------------------------------------------------------

    def _call_internal(self, messages, temperature=0.7, tools=None) -> LLMResponse:
        """Route to the appropriate provider and track usage."""
        model_lower = self.model_name.lower()

        if "longcat" in model_lower:
            result = self._call_longcat(messages, temperature, tools)
        elif "gemini" in model_lower:
            result = self._call_gemini_vertex(messages, temperature, tools)
        elif "deepseek" in model_lower:
            result = self._call_deepseek_direct(messages, temperature, tools)
        else:
            result = self._call_vectorengine(messages, temperature, tools)

        self.last_usage = result.usage
        return result

    # ------------------------------------------------------------------
    # Provider implementations
    # ------------------------------------------------------------------

    def _call_deepseek_direct(self, messages, temperature, tools=None) -> LLMResponse:
        if not self.deepseek_client:
            raise ValueError("DeepSeek key not found or client init failed")

        kwargs = {
            "model": "deepseek-chat",
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            kwargs["tools"] = tools

        response = self.deepseek_client.chat.completions.create(**kwargs)

        usage = LLMUsage()
        if response.usage:
            usage.prompt_tokens = response.usage.prompt_tokens or 0
            usage.completion_tokens = response.usage.completion_tokens or 0

        return LLMResponse(
            text=response.choices[0].message.content or "",
            usage=usage,
        )

    def _call_longcat(self, messages, temperature, tools=None) -> LLMResponse:
        """Call LongCat API (OpenAI-compatible). Supports reasoning mode for Thinking models."""
        if not self.longcat_client:
            raise ValueError("LongCat key not found or client init failed")

        kwargs = {
            "model": self.model_name,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": 4000,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        # Enable reasoning for Thinking models
        if "thinking" in self.model_name.lower():
            kwargs["extra_body"] = {"reasoning": {"effort": "low"}}

        response = self.longcat_client.chat.completions.create(**kwargs)

        usage = LLMUsage()
        if response.usage:
            usage.prompt_tokens = response.usage.prompt_tokens or 0
            usage.completion_tokens = response.usage.completion_tokens or 0

        return LLMResponse(
            text=response.choices[0].message.content or "",
            usage=usage,
        )

    def _call_vectorengine(self, messages, temperature, tools=None) -> LLMResponse:
        if not self.vectorengine_key:
            raise ValueError("VectorEngine key not found in keys.yaml")

        url = "https://api.vectorengine.ai/v1/responses"

        payload = {
            "model": self.model_name,
            "input": messages,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        headers = {
            'Accept': 'application/json',
            'Authorization': f'Bearer {self.vectorengine_key}',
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

    def _call_gemini_vertex(self, messages, temperature, tools=None) -> LLMResponse:
        if not self.vertex_custom_key:
            raise ValueError("Vertex Custom key not found in keys.yaml")

        client = genai.Client(
            vertexai=True,
            api_key=self.vertex_custom_key,
        )

        system_instr = None
        gemini_contents = []

        for m in messages:
            if m['role'] == 'system':
                system_instr = m['content']
            elif m['role'] == 'user':
                gemini_contents.append(types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=m['content'])]
                ))
            elif m['role'] == 'assistant':
                gemini_contents.append(types.Content(
                    role="model",
                    parts=[types.Part.from_text(text=m['content'])]
                ))

        config_args = {
            'temperature': temperature,
        }
        if system_instr:
            config_args['system_instruction'] = system_instr
        if tools:
            if isinstance(tools[0], dict) and 'function' in tools[0]:
                pass  # OpenAI format — skip (TODO: convert to Gemini Tool)
            else:
                config_args['tools'] = tools

        response = client.models.generate_content(
            model=self.model_name,
            contents=gemini_contents,
            config=types.GenerateContentConfig(**config_args)
        )

        usage = LLMUsage()
        if hasattr(response, 'usage_metadata') and response.usage_metadata:
            meta = response.usage_metadata
            usage.prompt_tokens = getattr(meta, 'prompt_token_count', 0) or 0
            usage.completion_tokens = getattr(meta, 'candidates_token_count', 0) or 0

        return LLMResponse(
            text=response.text or "",
            usage=usage,
        )


# ------------------------------------------------------------------
# Vanna Integration
# ------------------------------------------------------------------

try:
    from vanna.legacy.base import VannaBase
except ImportError:
    class VannaBase:
        pass


class GenericVannaLLM(VannaBase):
    def __init__(self, client: UnifiedLLMClient):
        self.client = client

    def system_message(self, message: str) -> dict:
        return {"role": "system", "content": message}

    def user_message(self, message: str) -> dict:
        return {"role": "user", "content": message}

    def assistant_message(self, message: str) -> dict:
        return {"role": "assistant", "content": message}

    def submit_prompt(self, prompt, **kwargs) -> str:
        return self.client.call_chat(prompt)
