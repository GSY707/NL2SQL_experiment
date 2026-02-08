"""
Spider Evaluation Adapter

Adapter for evaluating Spider dataset predictions.
"""

import logging
import os
import sys
from typing import Any

from .base import BaseEvalAdapter
from .models import EvalResult

logger = logging.getLogger(__name__)


class SpiderAdapter(BaseEvalAdapter):
    """Evaluation adapter for Spider dataset."""
    
    def __init__(self, path_config: dict[str, Any]):
        super().__init__(path_config)
        
        # Import Spider evaluation module
        try:
            eval_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "evaluation",
                "spider"
            )
            if eval_path not in sys.path:
                sys.path.insert(0, eval_path)
            
            from evaluation import Evaluator as SpiderEvaluator
            
            self.evaluator = SpiderEvaluator()
            self.evaluator.kmaps = self.evaluator.build_foreign_key_map_from_json(
                path_config.get("tables")
            )
            logger.info("Spider evaluator initialized")
        except Exception as e:
            logger.error(f"Failed to initialize Spider evaluator: {e}")
            self.evaluator = None
    
    def get_dataset_name(self) -> str:
        return "spider"
    
    def evaluate_single(
        self,
        pred_sql: str,
        gold_sql: str,
        db_id: str,
        db_path: str,
        **kwargs
    ) -> EvalResult:
        """Evaluate a single Spider prediction."""
        sample_id = kwargs.get("sample_id", "unknown")
        
        if not self.evaluator:
            return EvalResult(
                sample_id=sample_id,
                execution_match=False,
                exact_match=False,
                error="Evaluator not initialized"
            )
        
        try:
            # Use Spider evaluator
            db_dir = os.path.dirname(db_path)
            
            execution_match, exact_match = self.evaluator.evaluate_one(
                gold=gold_sql,
                predict=pred_sql,
                db_name=db_id,
                db_dir=db_dir,
                etype="exec",
                kmaps=self.evaluator.kmaps
            )
            
            return EvalResult(
                sample_id=sample_id,
                execution_match=execution_match,
                exact_match=exact_match
            )
            
        except Exception as e:
            logger.error(f"Evaluation error for {sample_id}: {e}")
            return EvalResult(
                sample_id=sample_id,
                execution_match=False,
                exact_match=False,
                error=str(e)
            )
