"""
Spider 2.0 Evaluation Adapter

Adapter for evaluating Spider 2.0 dataset predictions.
"""

import logging
import os
import sys
from typing import Any

from .base import BaseEvalAdapter
from .models import EvalResult

logger = logging.getLogger(__name__)


class Spider2Adapter(BaseEvalAdapter):
    """Evaluation adapter for Spider 2.0 dataset."""
    
    def __init__(self, path_config: dict[str, Any]):
        super().__init__(path_config)
        
        # Import Spider 2.0 evaluation module
        try:
            eval_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "evaluation",
                "spider2"
            )
            if eval_path not in sys.path:
                sys.path.insert(0, eval_path)
            
            from evaluate import evaluate_one
            
            self.evaluate_one = evaluate_one
            logger.info("Spider 2.0 evaluator initialized")
        except Exception as e:
            logger.error(f"Failed to initialize Spider 2.0 evaluator: {e}")
            self.evaluate_one = None
    
    def get_dataset_name(self) -> str:
        return "spider2"
    
    def evaluate_single(
        self,
        pred_sql: str,
        gold_sql: str,
        db_id: str,
        db_path: str,
        **kwargs
    ) -> EvalResult:
        """Evaluate a single Spider 2.0 prediction."""
        sample_id = kwargs.get("sample_id", "unknown")
        
        if not self.evaluate_one:
            return EvalResult(
                sample_id=sample_id,
                execution_match=False,
                error="Evaluator not initialized"
            )
        
        try:
            # Use Spider 2.0 evaluator
            result = self.evaluate_one(
                predicted_sql=pred_sql,
                ground_truth_sql=gold_sql,
                db_path=db_path
            )
            
            # Spider 2.0 typically returns execution match
            execution_match = result.get("execution_match", False)
            
            return EvalResult(
                sample_id=sample_id,
                execution_match=execution_match,
                exact_match=None,
                metadata=result
            )
            
        except Exception as e:
            logger.error(f"Evaluation error for {sample_id}: {e}")
            return EvalResult(
                sample_id=sample_id,
                execution_match=False,
                error=str(e)
            )
