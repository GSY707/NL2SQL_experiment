import os
import json
import logging
import random
import shutil
import subprocess
import time
import requests
import yaml
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, ClassVar

from google import genai as google_genai
from google.genai import types as google_genai_types
from openai import OpenAI

logger = logging.getLogger(__name__)

# ── Error pattern classification ──────────────────────────────────────────────
# Errors matching these patterns permanently disable the provider for this session.
_PERMANENT_ERROR_PATTERNS = [
    "model not found",
    "was not found or your project does not have access to it",
    "publisher model",
    "no such model",
    "model_not_found",
    "does not exist",
    "quota exceeded",
    "insufficient_quota",
    "insufficient funds",
    "payment required",
    "payment_required",
    "billing hard limit",
    "account has been deactivated",
    "organization has been disabled",
    # Chinese patterns
    "没有此模型",
    "配额达到上限",
    "余额不足",
]

# Errors matching these patterns are usually retryable and commonly model-scoped.
_RESOURCE_EXHAUSTED_PATTERNS = [
    "resource exhausted",
    "rate limit",
    "too many requests",
    "429",
    "requests per",
    # Chinese patterns
    "资源耗尽",
]

# Default cooldown used when a transient error does not produce a retry delay.
_DEFAULT_TRANSIENT_COOLDOWN_SECONDS = 5.0

# Truncated exponential backoff settings.
_INITIAL_BACKOFF_SECONDS = 1.0
_MAX_BACKOFF_SECONDS = 16.0
_MAX_RETRY_WINDOW_SECONDS = 60.0

# Common transient/non-fatal network or service-side error fragments.
_TRANSIENT_ERROR_PATTERNS = [
    "temporarily disabled",
    "timeout",
    "timed out",
    "deadline exceeded",
    "service unavailable",
    "internal server error",
    "connection reset",
    "connection aborted",
    "connection refused",
    "read timed out",
    "unexpected_eof_while_reading",
    "eof occurred in violation of protocol",
    "ssl",
    "503",
    "500",
    # Chinese patterns
    "超时",
    "服务不可用",
]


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
      - DeepSeek      (OpenAI SDK, base_url=deepseek)
      - LongCat       (OpenAI SDK, base_url=longcat)
      - Gemini        (Google AI API via API key — all Gemini models; or
                       Vertex AI global endpoint via OAuth access token)
      - VectorEngine  (REST API, OpenAI proxy)

    API availability tracking (class-level, shared across instances):
      - Providers that return "model not found" or "quota exceeded" are permanently
        disabled for the remainder of the Python session.
      - Providers that return other API errors (resource exhausted, network errors,
        etc.) are temporarily disabled for _TEMP_DISABLE_SECONDS seconds.

    Conversation logging (instance-level):
      - Each call to generate() or call_chat() appends entries to conversation_log
        in the format: "sys: …", "user: …", "LLM: …", "tool: …".
      - Call reset_conversation_log() before processing a new sample.
      - Call log_tool_call() from agent strategies to record tool interactions.
    """

    # Class-level API availability state (shared across all instances).
    # Permanent failures are model-scoped to avoid disabling an entire provider
    # because one model is unavailable.
    _permanently_disabled_models: ClassVar[set[str]] = set()
    # Service-wide transient failures are provider scoped.
    _temporarily_disabled_providers: ClassVar[dict[str, float]] = {}
    # Resource exhaustion is tracked at provider+model granularity.
    _temporarily_disabled_provider_models: ClassVar[dict[tuple[str, str], float]] = {}
    # Other transient API errors are model scoped.
    _temporarily_disabled_models: ClassVar[dict[str, float]] = {}
    _gemini_session: ClassVar[requests.Session | None] = None
    _gemini_access_token: ClassVar[str | None] = None
    _gemini_access_token_expiry: ClassVar[float] = 0.0
    _gemini_access_token_source: ClassVar[str | None] = None
    _gemini_project_id: ClassVar[str | None] = None
    _gcloud_executable: ClassVar[str | None] = None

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
    # Provider availability helpers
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

    @classmethod
    def _check_provider_available(cls, provider: str, model_name: str) -> None:
        """Raise RuntimeError if the provider/model is currently disabled."""
        if model_name in cls._permanently_disabled_models:
            raise RuntimeError(
                f"Model '{model_name}' is permanently disabled due to a previous fatal error "
                f"(model not found / quota exceeded)."
            )

        if provider in cls._temporarily_disabled_providers:
            expiry = cls._temporarily_disabled_providers[provider]
            remaining = expiry - time.monotonic()
            if remaining > 0:
                raise RuntimeError(
                    f"Provider '{provider}' is temporarily disabled for "
                    f"{int(remaining) + 1}s due to a recent API error."
                )
            # Cooldown has expired.
            del cls._temporarily_disabled_providers[provider]

        provider_model_key = (provider, model_name)
        if provider_model_key in cls._temporarily_disabled_provider_models:
            expiry = cls._temporarily_disabled_provider_models[provider_model_key]
            remaining = expiry - time.monotonic()
            if remaining > 0:
                raise RuntimeError(
                    f"Provider/model '{provider}/{model_name}' is temporarily disabled for "
                    f"{int(remaining) + 1}s due to a recent API error."
                )
            del cls._temporarily_disabled_provider_models[provider_model_key]

        if model_name in cls._temporarily_disabled_models:
            expiry = cls._temporarily_disabled_models[model_name]
            remaining = expiry - time.monotonic()
            if remaining > 0:
                raise RuntimeError(
                    f"Model '{model_name}' is temporarily disabled for "
                    f"{int(remaining) + 1}s due to a recent API error."
                )
            # Cooldown has expired.
            del cls._temporarily_disabled_models[model_name]

    @classmethod
    def _wait_until_available(cls, provider: str, model_name: str) -> float:
        """Block until provider/model cooldown expires. Returns total waited seconds."""
        waited = 0.0

        while True:
            # Permanent disable should fail fast.
            if model_name in cls._permanently_disabled_models:
                raise RuntimeError(
                    f"Model '{model_name}' is permanently disabled due to a previous fatal error "
                    f"(model not found / quota exceeded)."
                )

            now = time.monotonic()
            provider_remaining = 0.0
            provider_model_remaining = 0.0
            model_remaining = 0.0

            if provider in cls._temporarily_disabled_providers:
                provider_remaining = cls._temporarily_disabled_providers[provider] - now
                if provider_remaining <= 0:
                    del cls._temporarily_disabled_providers[provider]
                    provider_remaining = 0.0

            provider_model_key = (provider, model_name)
            if provider_model_key in cls._temporarily_disabled_provider_models:
                provider_model_remaining = cls._temporarily_disabled_provider_models[provider_model_key] - now
                if provider_model_remaining <= 0:
                    del cls._temporarily_disabled_provider_models[provider_model_key]
                    provider_model_remaining = 0.0

            if model_name in cls._temporarily_disabled_models:
                model_remaining = cls._temporarily_disabled_models[model_name] - now
                if model_remaining <= 0:
                    del cls._temporarily_disabled_models[model_name]
                    model_remaining = 0.0

            remaining = max(provider_remaining, provider_model_remaining, model_remaining)
            if remaining <= 0:
                return waited

            logger.warning(
                "Cooldown active for provider='%s', model='%s'. Waiting %.1fs before retry.",
                provider,
                model_name,
                remaining,
            )
            time.sleep(remaining)
            waited += remaining

    @staticmethod
    def _is_transient_error(error: Exception) -> bool:
        """Best-effort classifier for retryable transient API errors."""
        error_str = str(error).lower()

        if any(pat in error_str for pat in _PERMANENT_ERROR_PATTERNS):
            return False

        if any(pat in error_str for pat in _RESOURCE_EXHAUSTED_PATTERNS):
            return True

        return any(pat in error_str for pat in _TRANSIENT_ERROR_PATTERNS)

    @classmethod
    def _handle_api_error(
        cls,
        provider: str,
        model_name: str,
        error: Exception,
        disable_seconds: float | None = None,
    ) -> None:
        """Classify an API error and update the provider's availability state."""
        error_str = str(error).lower()
        cooldown = disable_seconds if disable_seconds is not None else _DEFAULT_TRANSIENT_COOLDOWN_SECONDS

        if any(pat in error_str for pat in _PERMANENT_ERROR_PATTERNS):
            logger.error(
                f"Permanently disabling model '{model_name}' due to fatal error: {error}"
            )
            cls._permanently_disabled_models.add(model_name)
        elif any(pat in error_str for pat in _RESOURCE_EXHAUSTED_PATTERNS):
            logger.warning(
                f"Temporarily disabling provider/model '{provider}/{model_name}' for "
                f"{cooldown:.1f}s (resource exhausted): {error}"
            )
            cls._temporarily_disabled_provider_models[(provider, model_name)] = time.monotonic() + cooldown
        else:
            logger.warning(
                f"Temporarily disabling model '{model_name}' for "
                f"{cooldown:.1f}s (API error): {error}"
            )
            cls._temporarily_disabled_models[model_name] = time.monotonic() + cooldown

    @staticmethod
    def _extract_retry_after_seconds(error: Exception) -> float | None:
        retry_after = getattr(error, "retry_after", None)
        if retry_after is None:
            return None
        try:
            retry_after_value = float(retry_after)
        except (TypeError, ValueError):
            return None
        return retry_after_value if retry_after_value > 0 else None

    @classmethod
    def _compute_retry_delay(cls, retry_index: int, error: Exception, started_at: float) -> float:
        elapsed = time.monotonic() - started_at
        remaining_budget = _MAX_RETRY_WINDOW_SECONDS - elapsed
        if remaining_budget <= 0:
            return 0.0

        retry_after = cls._extract_retry_after_seconds(error)
        if retry_after is not None:
            return min(retry_after, remaining_budget)

        base_delay = min(_INITIAL_BACKOFF_SECONDS * (2 ** max(retry_index - 1, 0)), _MAX_BACKOFF_SECONDS)
        jitter = random.uniform(0.0, min(1.0, base_delay / 2))
        return min(base_delay + jitter, remaining_budget)

    @classmethod
    def _get_gemini_session(cls) -> requests.Session:
        if cls._gemini_session is None:
            cls._gemini_session = requests.Session()
            cls._gemini_session.headers.update({
                "Accept": "application/json",
                "Content-Type": "application/json",
            })
        return cls._gemini_session

    def _resolve_gemini_project_id(self) -> str:
        if self.__class__._gemini_project_id:
            return self.__class__._gemini_project_id

        project_id = (
            self.config.get("vertex", {}).get("project_id")
            or self.config.get("gemini", {}).get("project_id")
            or os.environ.get("GOOGLE_CLOUD_PROJECT")
            or os.environ.get("GCLOUD_PROJECT")
        )
        if not project_id:
            result = subprocess.run(
                [self._get_gcloud_executable(), "config", "get-value", "project"],
                capture_output=True,
                text=True,
                check=True,
            )
            project_id = result.stdout.strip()

        if not project_id or project_id == "(unset)":
            raise RuntimeError(
                "Gemini global endpoint requires a GCP project ID. Set gcloud project or GOOGLE_CLOUD_PROJECT."
            )

        self.__class__._gemini_project_id = project_id
        return project_id

    def _resolve_gemini_service_account(self) -> str | None:
        return (
            self.config.get("vertex", {}).get("service_account_email")
            or self.config.get("gemini", {}).get("service_account_email")
            or os.environ.get("GOOGLE_IMPERSONATE_SERVICE_ACCOUNT")
            or os.environ.get("VERTEX_SERVICE_ACCOUNT_EMAIL")
        )

    def _get_gemini_access_token(self) -> str:
        cls = self.__class__
        now = time.monotonic()
        service_account = self._resolve_gemini_service_account()
        token_source = f"impersonate:{service_account}" if service_account else "gcloud-user"

        if (
            cls._gemini_access_token
            and now < cls._gemini_access_token_expiry
            and cls._gemini_access_token_source == token_source
        ):
            return cls._gemini_access_token

        command = [cls._get_gcloud_executable(), "auth", "print-access-token"]
        if service_account:
            command.append(f"--impersonate-service-account={service_account}")

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            if not service_account:
                raise RuntimeError("Failed to obtain gcloud access token for Gemini global endpoint.") from exc

            logger.warning(
                "Failed to impersonate service account '%s'; falling back to the active gcloud account. stderr=%s",
                service_account,
                (exc.stderr or "").strip(),
            )
            result = subprocess.run(
                [cls._get_gcloud_executable(), "auth", "print-access-token"],
                capture_output=True,
                text=True,
                check=True,
            )
            token_source = "gcloud-user"

        token = result.stdout.strip()
        if not token:
            raise RuntimeError("Failed to obtain gcloud access token for Gemini global endpoint.")

        cls._gemini_access_token = token
        cls._gemini_access_token_expiry = now + 300.0
        cls._gemini_access_token_source = token_source
        return token

    @classmethod
    def _get_gcloud_executable(cls) -> str:
        if cls._gcloud_executable:
            return cls._gcloud_executable

        candidates = [
            shutil.which("gcloud.cmd"),
            shutil.which("gcloud"),
            os.path.expandvars(r"%LOCALAPPDATA%\Google\Cloud SDK\google-cloud-sdk\bin\gcloud.cmd"),
            os.path.expandvars(r"%LOCALAPPDATA%\Google\Cloud SDK\google-cloud-sdk\bin\gcloud"),
        ]
        for candidate in candidates:
            if candidate and os.path.exists(candidate):
                cls._gcloud_executable = candidate
                return candidate

        raise RuntimeError("gcloud CLI not found. Gemini global endpoint requires gcloud authentication.")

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

        while True:
            self._wait_until_available(provider, self.model_name)

            model_lower = self.model_name.lower()
            try:
                if "longcat" in model_lower:
                    result = self._call_longcat(messages, temperature, tools)
                elif "gemini" in model_lower:
                    if self.gemini_api_key:
                        result = self._call_gemini_api(messages, temperature, tools)
                    else:
                        result = self._call_gemini_vertex(messages, temperature, tools)
                elif "deepseek" in model_lower:
                    result = self._call_deepseek_direct(messages, temperature, tools)
                else:
                    result = self._call_vectorengine(messages, temperature, tools)
                break
            except Exception as exc:
                if not self._is_transient_error(exc):
                    self._handle_api_error(provider, self.model_name, exc)
                    raise

                retries += 1
                retry_delay = self._compute_retry_delay(retries, exc, started_at)
                if retry_delay <= 0:
                    self._handle_api_error(provider, self.model_name, exc)
                    raise RuntimeError(
                        f"Exceeded transient retry window ({_MAX_RETRY_WINDOW_SECONDS:.0f}s) for "
                        f"provider='{provider}', model='{self.model_name}'. Last error: {exc}"
                    ) from exc

                self._handle_api_error(provider, self.model_name, exc, disable_seconds=retry_delay)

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

    def _call_gemini_api(self, messages, temperature, tools=None) -> LLMResponse:
        """Call Google AI API using the google-genai SDK with an API key.

        This path supports all public Gemini models (gemini-2.0-flash,
        gemini-2.5-pro, gemini-exp-*, etc.) via generativelanguage.googleapis.com.
        It is preferred over the Vertex AI path whenever ``gemini_api_key`` is set
        in keys.yaml.
        """
        if not self.gemini_api_key:
            raise ValueError("Google AI API key (gemini_api_key / gemini) not found in keys.yaml")

        client = google_genai.Client(api_key=self.gemini_api_key)

        system_instr = None
        gemini_contents = []

        for m in messages:
            if m['role'] == 'system':
                system_instr = m['content']
            elif m['role'] == 'user':
                gemini_contents.append(google_genai_types.Content(
                    role="user",
                    parts=[google_genai_types.Part.from_text(text=m['content'])]
                ))
            elif m['role'] == 'assistant':
                gemini_contents.append(google_genai_types.Content(
                    role="model",
                    parts=[google_genai_types.Part.from_text(text=m['content'])]
                ))

        config_args: dict = {'temperature': temperature}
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
            config=google_genai_types.GenerateContentConfig(**config_args),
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

    def _call_gemini_vertex(self, messages, temperature, tools=None) -> LLMResponse:
        """Call Gemini via Vertex AI REST API using gcloud OAuth access token.

        Fallback path used when no ``gemini_api_key`` is configured.
        Requires ``gcloud`` CLI to be authenticated.
        """
        project_id = self._resolve_gemini_project_id()
        access_token = self._get_gemini_access_token()

        system_instr = None
        gemini_contents = []

        for m in messages:
            if m['role'] == 'system':
                system_instr = m['content']
            elif m['role'] == 'user':
                gemini_contents.append({
                    "role": "user",
                    "parts": [{"text": m['content']}],
                })
            elif m['role'] == 'assistant':
                gemini_contents.append({
                    "role": "model",
                    "parts": [{"text": m['content']}],
                })

        payload = {
            "contents": gemini_contents,
            "generationConfig": {
                "temperature": temperature,
            },
        }
        if system_instr:
            payload['systemInstruction'] = {
                "parts": [{"text": system_instr}],
            }
        if tools:
            if isinstance(tools[0], dict) and 'function' in tools[0]:
                pass
            else:
                payload['tools'] = tools

        response = self._get_gemini_session().post(
            f"https://aiplatform.googleapis.com/v1/projects/{project_id}/locations/global/publishers/google/models/{self.model_name}:generateContent",
            headers={"Authorization": f"Bearer {access_token}"},
            json=payload,
            timeout=120,
        )
        if response.status_code >= 400:
            message = response.text
            retry_after = response.headers.get("Retry-After")
            try:
                error_payload = response.json()
                message = error_payload.get("error", {}).get("message", message)
            except ValueError:
                pass
            error = RuntimeError(f"Gemini API error ({response.status_code}): {message}")
            setattr(error, "status_code", response.status_code)
            if retry_after:
                setattr(error, "retry_after", retry_after)
            raise error

        response_json = response.json()

        usage = LLMUsage()
        usage_meta = response_json.get('usageMetadata', {})
        if usage_meta:
            usage.prompt_tokens = usage_meta.get('promptTokenCount', 0) or 0
            usage.completion_tokens = usage_meta.get('candidatesTokenCount', 0) or 0

        text_parts = []
        for candidate in response_json.get('candidates', []):
            content = candidate.get('content', {})
            for part in content.get('parts', []):
                part_text = part.get('text')
                if part_text:
                    text_parts.append(part_text)

        return LLMResponse(
            text="".join(text_parts),
            usage=usage,
        )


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
