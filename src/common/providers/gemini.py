"""Gemini provider implementation (Google AI API + Vertex AI REST)."""

from google import genai as google_genai
from google.genai import types as google_genai_types

from ..gcloud_auth import GCloudAuth
from ..llm_models import LLMResponse, LLMUsage
from .base import BaseProvider


class GeminiProvider(BaseProvider):
    """Calls Gemini via the Google AI API (api_key) or Vertex AI (gcloud OAuth).

    When *api_key* is provided the Google AI generativelanguage endpoint is used.
    Otherwise the provider falls back to the Vertex AI global endpoint using an
    OAuth access token obtained through :class:`GCloudAuth`.
    """

    def __init__(self, model_name: str, *, api_key: str | None = None, config: dict | None = None):
        self._model_name = model_name
        self._api_key = api_key
        self._config = config or {}

    def call(self, messages: list[dict], temperature: float, tools=None) -> LLMResponse:
        if self._api_key:
            return self._call_gemini_api(messages, temperature, tools)
        return self._call_gemini_vertex(messages, temperature, tools)

    # ------------------------------------------------------------------
    # Google AI API path (API key)
    # ------------------------------------------------------------------

    def _call_gemini_api(self, messages: list[dict], temperature: float, tools=None) -> LLMResponse:
        """Call Google AI API using the google-genai SDK with an API key."""
        client = google_genai.Client(api_key=self._api_key)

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
            model=self._model_name,
            contents=gemini_contents,
            config=google_genai_types.GenerateContentConfig(**config_args),
        )

        usage = LLMUsage()
        if hasattr(response, 'usage_metadata') and response.usage_metadata:
            meta = response.usage_metadata
            usage.prompt_tokens = getattr(meta, 'prompt_token_count', 0) or 0
            usage.completion_tokens = getattr(meta, 'candidates_token_count', 0) or 0
            usage.thinking_tokens = getattr(meta, 'thoughts_token_count', 0) or 0

        return LLMResponse(
            text=response.text or "",
            usage=usage,
        )

    # ------------------------------------------------------------------
    # Vertex AI REST path (gcloud OAuth)
    # ------------------------------------------------------------------

    def _call_gemini_vertex(self, messages: list[dict], temperature: float, tools=None) -> LLMResponse:
        """Call Gemini via Vertex AI REST API using gcloud OAuth access token."""
        project_id = GCloudAuth.resolve_gemini_project_id(self._config)
        access_token = GCloudAuth.get_gemini_access_token(self._config)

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

        response = GCloudAuth.get_gemini_session().post(
            f"https://aiplatform.googleapis.com/v1/projects/{project_id}/locations/global/publishers/google/models/{self._model_name}:generateContent",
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
            usage.thinking_tokens = usage_meta.get('thoughtsTokenCount', 0) or 0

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
