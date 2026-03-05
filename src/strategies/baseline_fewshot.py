"""
Few-Shot Baseline Strategy

Uses a fixed set of few-shot examples.
"""

import logging
from typing import Any

from ..data_loader.models import Sample
from .base import BaseStrategyExecutor
from .fewshot_selector import FewShotExampleSelector
from .models import StrategyMetrics
from .prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)


class FewShotBaseline(BaseStrategyExecutor):
    """Few-shot baseline strategy with fixed examples."""

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        examples_path = (
            config.get("strategies", {})
            .get("fewshot", {})
            .get("example_source")
        )
        self._selector = FewShotExampleSelector(examples_path=examples_path)
    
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
        Get few-shot examples for the sample via FewShotExampleSelector.
        """
        fewshot_cfg = strategy_config.get("strategies", {}).get("fewshot", {})
        n = fewshot_cfg.get("n_examples", 3)
        selection_strategy = fewshot_cfg.get("selection_strategy", "by_difficulty")

        difficulty = sample.difficulty if selection_strategy == "by_difficulty" else None

        examples = self._selector.select(
            dataset=sample.dataset,
            difficulty=difficulty,
            n=n,
        )

        if not examples:
            logger.warning(
                f"No few-shot examples available for dataset='{sample.dataset}' "
                f"difficulty='{difficulty}'. Using empty list."
            )

        return examples
