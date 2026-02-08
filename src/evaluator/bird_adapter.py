"""
BIRD Evaluation Adapter

Adapter for evaluating BIRD dataset predictions.
"""

import logging
import os
import sys
from typing import Any

from .base import BaseEvalAdapter
from .models import EvalResult

logger = logging.getLogger(__name__)


class BIRDAdapter(BaseEvalAdapter):
    """Evaluation adapter for BIRD dataset."""
    
    def __init__(self, path_config: dict[str, Any]):
        super().__init__(path_config)
        
        # Import BIRD evaluation module
        try:
            eval_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "evaluation",
                "bird"
            )
            if eval_path not in sys.path:
                sys.path.insert(0, eval_path)
            
            from evaluation import execute_sql
            
            self.execute_sql = execute_sql
            logger.info("BIRD evaluator initialized")
        except Exception as e:
            logger.error(f"Failed to initialize BIRD evaluator: {e}")
            self.execute_sql = None
    
    def get_dataset_name(self) -> str:
        return "bird"
    
    def evaluate_single(
        self,
        pred_sql: str,
        gold_sql: str,
        db_id: str,
        db_path: str,
        **kwargs
    ) -> EvalResult:
        """Evaluate a single BIRD prediction."""
        sample_id = kwargs.get("sample_id", "unknown")
        
        if not self.execute_sql:
            return EvalResult(
                sample_id=sample_id,
                execution_match=False,
                error="Evaluator not initialized"
            )
        
        try:
            # Execute both SQLs and compare results
            pred_result = self.execute_sql(pred_sql, db_path)
            gold_result = self.execute_sql(gold_sql, db_path)
            
            # Check if results match
            execution_match = pred_result == gold_result
            
            return EvalResult(
                sample_id=sample_id,
                execution_match=execution_match,
                exact_match=None  # BIRD typically uses execution accuracy only
            )
            
        except Exception as e:
            logger.error(f"Evaluation error for {sample_id}: {e}")
            return EvalResult(
                sample_id=sample_id,
                execution_match=False,
                error=str(e)
            )
