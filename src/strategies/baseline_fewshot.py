"""
Few-Shot Baseline Strategy

Uses a fixed set of few-shot examples.
"""

import logging
from typing import Any

from ..data_loader.models import Sample
from .base import BaseStrategyExecutor
from .models import StrategyMetrics
from .prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)


class FewShotBaseline(BaseStrategyExecutor):
    """Few-shot baseline strategy with fixed examples."""
    
    def get_strategy_name(self) -> str:
        return "baseline_fewshot"
    
    def _execute_strategy(
        self,
        sample: Sample,
        llm_client: Any,
        strategy_config: dict[str, Any],
        metrics: StrategyMetrics
    ) -> tuple[str | None, dict[str, Any]]:
        """Execute few-shot baseline strategy."""
        # Serialize schema
        schema_text = self._serialize_schema(sample, sample.question)
        
        # Get few-shot examples
        examples = self._get_fewshot_examples(sample, strategy_config)
        
        # Build prompt
        system_prompt, user_prompt = PromptBuilder.build_fewshot_prompt(
            db_id=sample.db_id,
            schema=schema_text,
            question=sample.question,
            examples=examples
        )
        
        # Call LLM
        response = self._call_llm(llm_client, system_prompt, user_prompt, metrics)
        
        # Extract SQL
        predicted_sql = self.sql_extractor.extract(response)
        
        intermediate = {
            "response": response,
            "schema_text": schema_text,
            "examples_count": len(examples)
        }
        
        return predicted_sql, intermediate
    
    def _get_fewshot_examples(
        self,
        sample: Sample,
        strategy_config: dict[str, Any]
    ) -> list[dict]:
        """
        Get few-shot examples for the sample.
        
        This is a simplified implementation that returns empty examples.
        A full implementation would load examples from a file or database.
        """
        # TODO: Implement example loading from configured source
        # For now, return empty list
        logger.warning("Few-shot examples not implemented, using empty list")
        return []
