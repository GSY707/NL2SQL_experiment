"""
Experiment Runner

Main orchestrator for running NL2SQL experiments.
"""

import logging
import os
import yaml
from datetime import datetime
from typing import Any

from ..data_loader.factory import DataLoaderFactory
from ..strategies.factory import StrategyFactory
from ..evaluator.evaluator import Evaluator
from ..common.llm_client import UnifiedLLMClient
from .config import ExperimentConfig
from .log_writer import LogWriter
from .progress_tracker import ProgressTracker

logger = logging.getLogger(__name__)

# Constants
DEFAULT_LOG_DIR = "log"


class ExperimentRunner:
    """Orchestrates NL2SQL experiments."""
    
    def __init__(self, config_path: str, path_config_path: str):
        """
        Initialize runner.
        
        Args:
            config_path: Path to config.yaml
            path_config_path: Path to path.yaml
        """
        # Load configurations
        with open(config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        
        with open(path_config_path, "r", encoding="utf-8") as f:
            self.path_config = yaml.safe_load(f)
        
        # Initialize components
        log_dir = self.config.get("logging", {}).get("root", DEFAULT_LOG_DIR)
        self.log_writer = LogWriter(os.path.join(log_dir, "experiments"))
        self.evaluator = Evaluator(self.path_config)
    
    def run(self, exp_config: ExperimentConfig) -> dict[str, Any]:
        """
        Run a single experiment.
        
        Args:
            exp_config: Experiment configuration
            
        Returns:
            Experiment summary
        """
        logger.info(f"Starting experiment: {exp_config.dataset} / {exp_config.strategy} / {exp_config.model}")
        
        # Override sampling config with CLI parameters if provided
        effective_config = dict(self.config)
        if exp_config.n_per_difficulty is not None or exp_config.difficulties is not None:
            sampling_override = dict(effective_config.get("sampling", {}))
            if exp_config.n_per_difficulty is not None:
                sampling_override["n_per_difficulty"] = exp_config.n_per_difficulty
            if exp_config.difficulties is not None:
                sampling_override["difficulties"] = exp_config.difficulties
            sampling_override["seed"] = exp_config.seed
            effective_config["sampling"] = sampling_override

        if exp_config.sample_ids is not None:
            sampling_override = dict(effective_config.get("sampling", {}))
            sampling_override["enabled"] = False
            sampling_override["n_per_difficulty"] = None
            sampling_override["difficulties"] = None
            sampling_override["seed"] = exp_config.seed
            effective_config["sampling"] = sampling_override
        
        # Load dataset
        logger.info("Loading dataset...")
        bundle = DataLoaderFactory.load_dataset(
            exp_config.dataset,
            self.path_config,
            effective_config,
            apply_sampling=True
        )
        samples = bundle.samples

        if exp_config.sample_ids is not None:
            requested_sample_ids = set(exp_config.sample_ids)
            samples = [sample for sample in samples if sample.sample_id in requested_sample_ids]
            missing_sample_ids = sorted(requested_sample_ids - {sample.sample_id for sample in samples})
            if missing_sample_ids:
                logger.warning(
                    "Requested sample IDs not found in loaded dataset: %s",
                    ", ".join(missing_sample_ids[:20]),
                )
        logger.info(f"Loaded {len(samples)} samples")
        
        if not samples:
            raise ValueError("No samples loaded")
        
        # Create strategy executor
        logger.info(f"Initializing strategy: {exp_config.strategy}")
        strategy = StrategyFactory.create_strategy(exp_config.strategy, self.config)
        
        # Initialize LLM client
        logger.info(f"Initializing LLM client: {exp_config.model}")
        llm_client = self._create_llm_client(exp_config.model)
        
        # Prepare log file
        log_path = self.log_writer.get_log_path(
            exp_config.dataset,
            exp_config.strategy,
            exp_config.model,
            task_id=exp_config.task_id,
        )
        
        # Check for resume
        completed_ids = set()
        if exp_config.resume and os.path.exists(log_path):
            completed_ids = self.log_writer.read_completed_ids(log_path)
            logger.info(f"Resuming from {len(completed_ids)} successful samples")
        
        # Run experiment
        tracker = ProgressTracker(
            total=len(samples),
            experiment_id=f"{exp_config.dataset}_{exp_config.strategy}_{exp_config.model}"
        )
        run_total_input_tokens = 0
        run_total_output_tokens = 0
        run_total_thinking_tokens = 0
        run_reflection_input_tokens = 0
        run_reflection_output_tokens = 0
        run_reflection_thinking_tokens = 0
        adapter = self.evaluator._get_adapter(exp_config.dataset)
        
        for sample in samples:
            # Skip if already completed
            if sample.sample_id in completed_ids:
                tracker.update(sample.sample_id, "skipped")
                continue

            # Reset conversation log before each sample so each record is independent.
            if hasattr(llm_client, 'reset_conversation_log'):
                llm_client.reset_conversation_log()

            # Execute strategy on sample
            result = strategy.execute(sample, llm_client, self.config)
            run_total_input_tokens += result.metrics.total_input_tokens
            run_total_output_tokens += result.metrics.total_output_tokens
            run_total_thinking_tokens += result.metrics.total_thinking_tokens

            # Warn if a successful LLM call reports zero tokens (likely tracking bug)
            if (
                result.status == "success"
                and result.metrics.api_calls > 0
                and result.metrics.total_input_tokens == 0
                and result.metrics.total_output_tokens == 0
            ):
                logger.warning(
                    "Sample %s succeeded with %d API call(s) but 0 tokens — possible tracking issue",
                    sample.sample_id,
                    result.metrics.api_calls,
                )

            # Capture the main solving conversation before any optional reflection resets it.
            conversation_log = []
            if hasattr(llm_client, 'conversation_log'):
                conversation_log = list(llm_client.conversation_log)

            sample_eval = None
            reflection = None
            reflection_log: list[str] = []
            if result.predicted_sql:
                sample_eval = adapter.evaluate_single(
                    pred_sql=result.predicted_sql,
                    gold_sql=sample.gold_sql,
                    db_id=sample.db_id,
                    db_path=sample.db_path,
                    sample_id=sample.sample_id,
                )

                if (
                    not sample_eval.execution_match
                    and hasattr(strategy, "debug_reflect_on_error")
                ):
                    if hasattr(llm_client, 'reset_conversation_log'):
                        llm_client.reset_conversation_log()
                    try:
                        reflection = strategy.debug_reflect_on_error(
                            sample=sample,
                            llm_client=llm_client,
                            strategy_config=self.config,
                            predicted_sql=result.predicted_sql,
                            evaluation_error=sample_eval.error,
                        )
                    except Exception as exc:
                        logger.warning(
                            "Debug reflection failed for %s: %s",
                            sample.sample_id,
                            exc,
                        )
                        reflection = {
                            "status": "error",
                            "error_message": str(exc),
                        }
                    if hasattr(llm_client, 'conversation_log'):
                        reflection_log = list(llm_client.conversation_log)

            # Track reflection tokens separately (not merged into run totals).
            if reflection and isinstance(reflection, dict):
                ref_metrics = reflection.get("metrics", {})
                if isinstance(ref_metrics, dict):
                    run_reflection_input_tokens += ref_metrics.get("total_input_tokens", 0)
                    run_reflection_output_tokens += ref_metrics.get("total_output_tokens", 0)
                    run_reflection_thinking_tokens += ref_metrics.get("total_thinking_tokens", 0)

            # Create log record
            record = {
                "dataset": exp_config.dataset,
                "strategy": exp_config.strategy,
                "model": exp_config.model,
                "task_id": exp_config.task_id,
                "sample_id": sample.sample_id,
                "db_id": sample.db_id,
                "question": sample.question,
                "gold_sql": sample.gold_sql,
                "output": {
                    "predicted_sql": result.predicted_sql,
                    "final_answer_sql": result.predicted_sql,
                    "status": result.status,
                    "error_message": result.error_message,
                    "evaluation": (
                        {
                            "execution_match": sample_eval.execution_match,
                            "exact_match": sample_eval.exact_match,
                            "error": sample_eval.error,
                        }
                        if sample_eval is not None
                        else None
                    ),
                    "metrics": {
                        "total_input_tokens": result.metrics.total_input_tokens,
                        "total_output_tokens": result.metrics.total_output_tokens,
                        "total_thinking_tokens": result.metrics.total_thinking_tokens,
                        "api_calls": result.metrics.api_calls,
                        "execution_time_ms": result.metrics.execution_time_ms
                    },
                    "intermediate_outputs": result.intermediate_outputs,
                    "reflection": reflection,
                },
                "conversation_log": conversation_log,
                "reflection_log": reflection_log,
                "timestamp": datetime.now().isoformat()
            }
            
            # Write to log
            self.log_writer.append(record, log_path)
            
            # Update progress
            tracker.update(sample.sample_id, result.status)
        
        print()  # New line after progress
        
        # Get summary
        summary = tracker.get_summary()
        summary["run_total_input_tokens"] = run_total_input_tokens
        summary["run_total_output_tokens"] = run_total_output_tokens
        summary["run_total_thinking_tokens"] = run_total_thinking_tokens
        summary["run_reflection_input_tokens"] = run_reflection_input_tokens
        summary["run_reflection_output_tokens"] = run_reflection_output_tokens
        summary["run_reflection_thinking_tokens"] = run_reflection_thinking_tokens
        logger.info(f"Experiment complete: {summary['completed']}/{summary['total']} samples")
        
        # Auto-evaluate if requested
        if exp_config.auto_evaluate:
            logger.info("Running evaluation...")
            try:
                eval_summary = self.evaluator.evaluate_from_log(log_path, samples)
                summary["evaluation"] = {
                    "execution_accuracy": eval_summary.execution_accuracy,
                    "exact_match_accuracy": eval_summary.exact_match_accuracy,
                    "by_difficulty": eval_summary.by_difficulty
                }
                logger.info(f"Execution Accuracy: {eval_summary.execution_accuracy:.2%}")
            except Exception as e:
                logger.error(f"Evaluation failed: {e}")
                summary["evaluation_error"] = str(e)
        
        summary["log_path"] = log_path
        return summary
    
    def _create_llm_client(self, model_name: str):
        """Create LLM client for the specified model."""
        try:
            from ..common.llm_client import UnifiedLLMClient
            client = UnifiedLLMClient(model_name=model_name, config=self.config)
            return client
        except Exception as e:
            logger.error(f"Failed to create LLM client: {e}")
            raise
    
    def evaluate_only(self, log_path: str):
        """
        Run evaluation only on an existing log file.
        
        Args:
            log_path: Path to log file
        """
        logger.info(f"Evaluating log: {log_path}")
        
        # Read log to get dataset info
        with open(log_path, "r") as f:
            first_line = f.readline()
            if first_line:
                first_record = yaml.safe_load(first_line)
                dataset = first_record.get("dataset")
            else:
                raise ValueError("Empty log file")
        
        # Load dataset samples for reference
        bundle = DataLoaderFactory.load_dataset(
            dataset,
            self.path_config,
            self.config,
            apply_sampling=False  # Load all samples
        )
        
        # Run evaluation
        eval_summary = self.evaluator.evaluate_from_log(log_path, bundle.samples)
        
        # Print results
        print(f"\n=== Evaluation Results ===")
        print(f"Dataset: {eval_summary.dataset}")
        print(f"Strategy: {eval_summary.strategy}")
        print(f"Model: {eval_summary.model}")
        print(f"Total Samples: {eval_summary.total_samples}")
        print(f"Evaluated: {eval_summary.evaluated_samples}")
        print(f"Execution Accuracy: {eval_summary.execution_accuracy:.2%}")
        if eval_summary.exact_match_accuracy:
            print(f"Exact Match Accuracy: {eval_summary.exact_match_accuracy:.2%}")
        
        if eval_summary.by_difficulty:
            print(f"\nBy Difficulty:")
            for difficulty, metrics in eval_summary.by_difficulty.items():
                print(f"  {difficulty}: {metrics['execution_accuracy']:.2%} ({metrics['evaluated']}/{metrics['count']})")
