"""
Unified LLM Client

Provides a single interface for multiple LLM providers (DeepSeek, LongCat,
Gemini, VectorEngine).  Provider implementations, error handling, and
Google Cloud authentication are in separate modules under ``src.common``.
"""

import json
import logging
import os
import time
import yaml
from typing import TYPE_CHECKING

from .llm_models import LLMUsage, LLMResponse  # re-export for backward compat
from .error_handler import ProviderErrorHandler, _MAX_RETRY_WINDOW_SECONDS
from .providers.deepseek import DeepSeekProvider
from .providers.longcat import LongCatProvider
from .providers.gemini import GeminiProvider
from .providers.vectorengine import VectorEngineProvider

logger = logging.getLogger(__name__)

# Keep public re-exports so ``from src.common.llm_client import LLMUsage``
# continues to work everywhere.
__all__ = ["UnifiedLLMClient", "LLMUsage", "LLMResponse", "GenericVannaLLM"]

class UnifiedLLMClient:
    """
    Unified LLM client supporting multiple providers:
      - DeepSeek      (OpenAI SDK, base_url=deepseek)
      - LongCat       (OpenAI SDK, base_url=longcat)
      - Gemini        (Google AI API via API key; or Vertex AI via OAuth)
      - VectorEngine  (REST API, OpenAI proxy)

    API availability tracking is delegated to :class:`ProviderErrorHandler`.
    Provider implementations live in ``src.common.providers``.

    Conversation logging (instance-level):
      - Each call to generate() or call_chat() appends entries to conversation_log.
      - Call reset_conversation_log() before processing a new sample.
      - Call log_tool_call() from agent strategies to record tool interactions.
    """

    def __init__(self, model_name="gpt-4o-mini", config=None):
        self.model_name = model_name
        self.config = config or {}
        self.last_usage = LLMUsage()
        # Per-instance conversation log.
        self.conversation_log: list[str] = []
        self._logged_msg_count: int = 0  # tracks how many messages from call_chat have been logged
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
                # Google AI API key — enables all Gemini models via generativelanguage.googleapis.com.
                # Accepts either 'gemini_api_key' or the legacy 'gemini' key name.
                self.gemini_api_key = keys.get('gemini_api_key') or keys.get('gemini')
        else:
            logger.warning("keys.yaml not found.")
            self.vectorengine_key = None
            self.vertex_custom_key = None
            self.deepseek_key = None
            self.longcat_key = None
            self.gemini_api_key = None

    def _init_clients(self):
        """Initialize the provider for the current model."""
        model_lower = self.model_name.lower()

        if "longcat" in model_lower and self.longcat_key:
            self._provider_impl = LongCatProvider(self.longcat_key, self.model_name)
        elif "gemini" in model_lower:
            self._provider_impl = GeminiProvider(
                self.model_name,
                api_key=self.gemini_api_key,
                config=self.config,
            )
        elif "deepseek" in model_lower and self.deepseek_key:
            self._provider_impl = DeepSeekProvider(self.deepseek_key)
        elif self.vectorengine_key:
            self._provider_impl = VectorEngineProvider(self.vectorengine_key, self.model_name)
        else:
            self._provider_impl = None

    # ------------------------------------------------------------------
    # Conversation log helpers
    # ------------------------------------------------------------------

    def reset_conversation_log(self) -> None:
        """Clear the conversation log before processing a new sample."""
        self.conversation_log = []
        self._logged_msg_count = 0

    def log_tool_call(self, tool_name: str, args: dict, result: str) -> None:
        """
        Append a tool-call entry and its result to the conversation log.
        Should be called by agent strategies after executing each tool.
        """
        try:
            args_str = json.dumps(args, ensure_ascii=False)
        except Exception:
            args_str = str(args)
        self.conversation_log.append(f"LLM: call_tool({tool_name}, {args_str})")
        self.conversation_log.append(f"tool: {result}")

    # ------------------------------------------------------------------
    # Provider availability (delegated to ProviderErrorHandler)
    # ------------------------------------------------------------------

    def _get_provider(self) -> str:
        """Return the provider key for the current model."""
        model_lower = self.model_name.lower()
        if "longcat" in model_lower:
            return "longcat"
        if "gemini" in model_lower:
            return "gemini"
        if "deepseek" in model_lower:
            return "deepseek"
        return "vectorengine"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self, system_prompt: str, user_prompt: str, temperature: float = 0.0) -> LLMResponse:
        """
        Generate response from system + user prompts.
        Returns LLMResponse with text and token usage.
        Appends entries to conversation_log.
        """
        # Log the outgoing prompts.
        if system_prompt:
            self.conversation_log.append(f"sys: {system_prompt}")
        self.conversation_log.append(f"user: {user_prompt}")

        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": user_prompt})
        result = self._call_internal(messages, temperature)

        self.conversation_log.append(f"LLM: {result.text}")
        return result

    def call_chat(self, messages, temperature=0.7, tools=None) -> str:
        """
        Unified chat method returning plain text.
        Backward-compatible for Agent strategy and Vanna.
        Token usage is stored in self.last_usage after each call.
        Appends only *new* messages to conversation_log to avoid duplicating history.
        Assistant messages from history are prefixed with "LLM (history):" to
        distinguish them from fresh responses.
        """
        # Log only messages that haven't been logged yet (avoids re-logging history
        # when the agent calls this method multiple times with a growing message list).
        for msg in messages[self._logged_msg_count:]:
            role = msg.get("role", "")
            content = msg.get("content", "")
            if role == "system":
                self.conversation_log.append(f"sys: {content}")
            elif role == "user":
                self.conversation_log.append(f"user: {content}")
            elif role == "assistant":
                # This branch is reached only when the counter drifts out of sync
                # (e.g. if reset_conversation_log is called mid-session).  Label
                # these entries clearly to distinguish them from live responses.
                self.conversation_log.append(f"LLM (history): {content}")

        # Advance the counter to the end of the current message list so the next
        # call only logs newly appended messages.
        self._logged_msg_count = len(messages)

        result = self._call_internal(messages, temperature, tools)
        self.conversation_log.append(f"LLM: {result.text}")
        # Advance past the fresh LLM response that the caller will append next.
        self._logged_msg_count += 1
        return result.text

    # ------------------------------------------------------------------
    # Internal routing
    # ------------------------------------------------------------------

    def _call_internal(self, messages, temperature=0.7, tools=None) -> LLMResponse:
        """Route to the appropriate provider, wait through cooldowns, and track usage."""
        provider = self._get_provider()
        retries = 0
        started_at = time.monotonic()

        if self._provider_impl is None:
            raise RuntimeError(
                f"No provider configured for model '{self.model_name}'. "
                "Check keys.yaml and model name."
            )

        while True:
            ProviderErrorHandler.wait_until_available(provider, self.model_name)

            try:
                result = self._provider_impl.call(messages, temperature, tools)
                break
            except Exception as exc:
                if not ProviderErrorHandler.is_transient_error(exc):
                    ProviderErrorHandler.handle_api_error(provider, self.model_name, exc)
                    raise

                retries += 1
                retry_delay = ProviderErrorHandler.compute_retry_delay(retries, exc, started_at)
                if retry_delay <= 0:
                    ProviderErrorHandler.handle_api_error(provider, self.model_name, exc)
                    raise RuntimeError(
                        f"Exceeded transient retry window ({_MAX_RETRY_WINDOW_SECONDS:.0f}s) for "
                        f"provider='{provider}', model='{self.model_name}'. Last error: {exc}"
                    ) from exc

                ProviderErrorHandler.handle_api_error(provider, self.model_name, exc, disable_seconds=retry_delay)

                logger.warning(
                    "Transient API error on provider='%s', model='%s' (retry %d, waiting %.1fs): %s",
                    provider,
                    self.model_name,
                    retries,
                    retry_delay,
                    exc,
                )
                time.sleep(retry_delay)

        self.last_usage = result.usage
        return result


# ------------------------------------------------------------------
# Vanna Integration
# ------------------------------------------------------------------

if TYPE_CHECKING:
    from vanna.legacy.base.base import VannaBase as _VannaBase
else:
    try:
        from vanna.legacy.base.base import VannaBase as _VannaBase
    except ImportError:
        _VannaBase = object


class GenericVannaLLM(_VannaBase):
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
