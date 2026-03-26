"""
Main Evaluator

Main evaluation orchestrator that uses dataset-specific adapters.
"""

import json
import logging
from typing import Any

from .base import BaseEvalAdapter
from .spider_adapter import SpiderAdapter
from .bird_adapter import BIRDAdapter
from .cosql_adapter import CoSQLAdapter
from .spider2_adapter import Spider2Adapter
from .models import EvalResult, EvaluationSummary

logger = logging.getLogger(__name__)


class Evaluator:
    """Main evaluator for all datasets."""
    
    ADAPTERS = {
        "spider": SpiderAdapter,
        "bird": BIRDAdapter,
        "cosql": CoSQLAdapter,
        "spider2": Spider2Adapter,
    }
    
    def __init__(self, path_config: dict[str, Any]):
        """
        Initialize evaluator.
        
        Args:
            path_config: Path configuration
        """
        self.path_config = path_config
        self.adapters = {}
    
    def _get_adapter(self, dataset: str) -> BaseEvalAdapter:
        """Get or create adapter for dataset."""
        if dataset not in self.adapters:
            adapter_class = self.ADAPTERS.get(dataset)
            if not adapter_class:
                raise ValueError(f"Unknown dataset: {dataset}")
            
            dataset_paths = self.path_config.get("data", {}).get(dataset, {})
            self.adapters[dataset] = adapter_class(dataset_paths)
        
        return self.adapters[dataset]
    
    def evaluate_from_log(
        self,
        log_path: str,
        samples: list[Any]
    ) -> EvaluationSummary:
        """
        Evaluate predictions from a log file.
        
        Args:
            log_path: Path to JSONL log file
            samples: List of Sample objects for reference
            
        Returns:
            EvaluationSummary
        """
        logger.info(f"Evaluating from log: {log_path}")
        
        # Read log file
        predictions_by_sample: dict[str, dict[str, Any]] = {}
        anonymous_predictions: list[dict[str, Any]] = []
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    prediction = json.loads(line)
                    sample_id = prediction.get("sample_id")
                    if sample_id:
                        predictions_by_sample[sample_id] = prediction
                    else:
                        anonymous_predictions.append(prediction)

        predictions = list(predictions_by_sample.values()) + anonymous_predictions
        
        if not predictions:
            raise ValueError(f"No predictions found in log: {log_path}")
        
        # Get dataset info from first prediction
        first_pred = predictions[0]
        dataset = first_pred.get("dataset")
        strategy = first_pred.get("strategy", "unknown")
        model = first_pred.get("model", "unknown")
        
        # Get adapter
        adapter = self._get_adapter(dataset)
        
        # Create sample lookup
        sample_lookup = {s.sample_id: s for s in samples}
        
        # Evaluate each prediction
        results = []
        for pred in predictions:
            sample_id = pred.get("sample_id")
            predicted_sql = pred.get("output", {}).get("predicted_sql")
            
            if not predicted_sql:
                logger.warning(f"No predicted SQL for {sample_id}")
                continue
            
            sample = sample_lookup.get(sample_id)
            if not sample:
                logger.warning(f"Sample not found: {sample_id}")
                continue
            
            # Evaluate
            eval_result = adapter.evaluate_single(
                pred_sql=predicted_sql,
                gold_sql=sample.gold_sql,
                db_id=sample.db_id,
                db_path=sample.db_path,
                sample_id=sample_id
            )
            results.append((sample, eval_result))
        
        # Calculate summary statistics
        return self._generate_summary(dataset, strategy, model, results)
    
    def _generate_summary(
        self,
        dataset: str,
        strategy: str,
        model: str,
        results: list[tuple[Any, EvalResult]]
    ) -> EvaluationSummary:
        """Generate evaluation summary."""
        total = len(results)
        evaluated = sum(1 for _, r in results if not r.error)
        
        if evaluated == 0:
            return EvaluationSummary(
                dataset=dataset,
                strategy=strategy,
                model=model,
                total_samples=total,
                evaluated_samples=0,
                execution_accuracy=0.0,
                errors=["No samples successfully evaluated"]
            )
        
        # Calculate overall accuracy
        exec_correct = sum(1 for _, r in results if r.execution_match)
        execution_accuracy = exec_correct / evaluated if evaluated > 0 else 0.0
        
        # Calculate exact match if available
        exact_match_results = [r for _, r in results if r.exact_match is not None]
        exact_match_accuracy = None
        if exact_match_results:
            exact_correct = sum(1 for r in exact_match_results if r.exact_match)
            exact_match_accuracy = exact_correct / len(exact_match_results)
        
        # Calculate by difficulty
        by_difficulty = {}
        difficulty_groups = {}
        for sample, result in results:
            if sample.difficulty:
                if sample.difficulty not in difficulty_groups:
                    difficulty_groups[sample.difficulty] = []
                difficulty_groups[sample.difficulty].append(result)
        
        for difficulty, diff_results in difficulty_groups.items():
            diff_evaluated = sum(1 for r in diff_results if not r.error)
            diff_correct = sum(1 for r in diff_results if r.execution_match)
            by_difficulty[difficulty] = {
                "count": len(diff_results),
                "evaluated": diff_evaluated,
                "execution_accuracy": diff_correct / diff_evaluated if diff_evaluated > 0 else 0.0
            }
        
        # Collect errors
        errors = [r.error for _, r in results if r.error]
        
        return EvaluationSummary(
            dataset=dataset,
            strategy=strategy,
            model=model,
            total_samples=total,
            evaluated_samples=evaluated,
            execution_accuracy=execution_accuracy,
            exact_match_accuracy=exact_match_accuracy,
            by_difficulty=by_difficulty,
            errors=errors[:10]  # Limit to first 10 errors
        )
