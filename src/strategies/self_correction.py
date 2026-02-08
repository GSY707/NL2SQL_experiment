"""
Self-Correction Strategy

Attempts to correct SQL errors through iterative refinement.
"""

import logging
from typing import Any

from ..data_loader.models import Sample
from ..data_loader.db_connector import DBConnector
from .base import BaseStrategyExecutor
from .models import StrategyMetrics
from .prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)


class SelfCorrectionStrategy(BaseStrategyExecutor):
    """Self-correction strategy with execution feedback."""
    
    def get_strategy_name(self) -> str:
        return "self_correction"
    
    def _execute_strategy(
        self,
        sample: Sample,
        llm_client: Any,
        strategy_config: dict[str, Any],
        metrics: StrategyMetrics
    ) -> tuple[str | None, dict[str, Any]]:
        """Execute self-correction strategy."""
        max_corrections = strategy_config.get("max_corrections", 2)
        
        # First attempt - use direct baseline
        schema_text = self._serialize_schema(sample, sample.question)
        system_prompt, user_prompt = PromptBuilder.build_direct_prompt(
            db_id=sample.db_id,
            schema=schema_text,
            question=sample.question
        )
        
        response = self._call_llm(llm_client, system_prompt, user_prompt, metrics)
        predicted_sql = self.sql_extractor.extract(response)
        
        if not predicted_sql:
            return None, {"error": "Failed to extract SQL from initial response"}
        
        # Try to execute and correct if there are errors
        attempts = []
        current_sql = predicted_sql
        
        for attempt in range(max_corrections):
            # Try to execute SQL
            try:
                with DBConnector(sample.db_path) as conn:
                    results, columns = conn.execute(current_sql, timeout=10)
                # Success! Return the SQL
                logger.info(f"SQL executed successfully on attempt {attempt + 1}")
                break
            except Exception as e:
                error_message = str(e)
                logger.info(f"SQL execution failed on attempt {attempt + 1}: {error_message}")
                attempts.append({
                    "attempt": attempt + 1,
                    "sql": current_sql,
                    "error": error_message
                })
                
                # If this was the last attempt, return the last SQL anyway
                if attempt == max_corrections - 1:
                    logger.warning(f"Max corrections reached, returning last SQL")
                    break
                
                # Generate correction prompt
                system_prompt, user_prompt = PromptBuilder.build_self_correction_prompt(
                    db_id=sample.db_id,
                    schema=schema_text,
                    question=sample.question,
                    previous_sql=current_sql,
                    error_message=error_message
                )
                
                # Get corrected SQL
                response = self._call_llm(llm_client, system_prompt, user_prompt, metrics)
                corrected_sql = self.sql_extractor.extract(response)
                
                if not corrected_sql:
                    logger.warning("Failed to extract corrected SQL, stopping")
                    break
                
                current_sql = corrected_sql
        
        intermediate = {
            "schema_text": schema_text,
            "attempts": attempts,
            "final_sql": current_sql,
            "correction_count": len(attempts)
        }
        
        return current_sql, intermediate
