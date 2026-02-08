"""
CoSQL Evaluation Adapter

Adapter for evaluating CoSQL dataset predictions.
"""

import logging
import os
import sys
from typing import Any

from .base import BaseEvalAdapter
from .models import EvalResult

logger = logging.getLogger(__name__)


class CoSQLAdapter(BaseEvalAdapter):
    """Evaluation adapter for CoSQL dataset."""
    
    def __init__(self, path_config: dict[str, Any]):
        super().__init__(path_config)
        
        # Import CoSQL evaluation module (uses Spider's evaluation)
        try:
            eval_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "evaluation",
                "cosql"
            )
            if eval_path not in sys.path:
                sys.path.insert(0, eval_path)
            
            from evaluation import evaluate
            
            self.evaluate_func = evaluate
            logger.info("CoSQL evaluator initialized")
        except Exception as e:
            logger.warning(f"Failed to initialize CoSQL evaluator: {e}, falling back to Spider evaluator")
            # Fallback to Spider evaluator
            spider_eval_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "evaluation",
                "spider"
            )
            if spider_eval_path not in sys.path:
                sys.path.insert(0, spider_eval_path)
            
            try:
                from evaluation import Evaluator as SpiderEvaluator
                self.spider_evaluator = SpiderEvaluator()
                self.evaluate_func = None
            except:
                self.spider_evaluator = None
                self.evaluate_func = None
    
    def get_dataset_name(self) -> str:
        return "cosql"
    
    def evaluate_single(
        self,
        pred_sql: str,
        gold_sql: str,
        db_id: str,
        db_path: str,
        **kwargs
    ) -> EvalResult:
        """Evaluate a single CoSQL prediction."""
        sample_id = kwargs.get("sample_id", "unknown")
        
        try:
            # Use Spider-style evaluation for individual turns
            if hasattr(self, 'spider_evaluator') and self.spider_evaluator:
                db_dir = os.path.dirname(db_path)
                
                execution_match, exact_match = self.spider_evaluator.evaluate_one(
                    gold=gold_sql,
                    predict=pred_sql,
                    db_name=db_id,
                    db_dir=db_dir,
                    etype="exec",
                    kmaps=getattr(self.spider_evaluator, 'kmaps', {})
                )
                
                return EvalResult(
                    sample_id=sample_id,
                    execution_match=execution_match,
                    exact_match=exact_match
                )
            else:
                return EvalResult(
                    sample_id=sample_id,
                    execution_match=False,
                    error="Evaluator not initialized"
                )
            
        except Exception as e:
            logger.error(f"Evaluation error for {sample_id}: {e}")
            return EvalResult(
                sample_id=sample_id,
                execution_match=False,
                error=str(e)
            )
