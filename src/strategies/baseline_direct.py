"""
Direct Baseline Strategy

Simple direct generation without few-shot examples.
"""

import logging
from typing import Any

from ..data_loader.models import Sample
from .base import BaseStrategyExecutor
from .models import StrategyMetrics
from .prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)


class DirectBaseline(BaseStrategyExecutor):
    """Direct baseline strategy - no few-shot examples."""
    
    def get_strategy_name(self) -> str:
        return "baseline_direct"
    
    def _execute_strategy(
        self,
        sample: Sample,
        llm_client: Any,
        strategy_config: dict[str, Any],
        metrics: StrategyMetrics
    ) -> tuple[str | None, dict[str, Any]]:
        """Execute direct baseline strategy."""
        # Serialize schema
        schema_text = self._serialize_schema(sample, sample.question)
        
        # Build prompt
        system_prompt, user_prompt = PromptBuilder.build_direct_prompt(
            db_id=sample.db_id,
            schema=schema_text,
            question=sample.question
        )
        
        # Call LLM
        response = self._call_llm(llm_client, system_prompt, user_prompt, metrics)
        
        # Extract SQL
        predicted_sql = self.sql_extractor.extract(response)
        
        intermediate = {
            "response": response,
            "schema_text": schema_text
        }
        
        return predicted_sql, intermediate
