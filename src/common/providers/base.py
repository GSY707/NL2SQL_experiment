"""Abstract base class for LLM providers."""

from abc import ABC, abstractmethod

from ..llm_models import LLMResponse


class BaseProvider(ABC):
    """Interface that every LLM provider must implement."""

    @abstractmethod
    def call(self, messages: list[dict], temperature: float, tools=None) -> LLMResponse:
        """Send a chat completion request and return an LLMResponse."""
