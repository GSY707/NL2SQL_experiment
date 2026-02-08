"""
CLI Entry Point for Experiment Runner

Provides command-line interface for running NL2SQL experiments.
"""

import argparse
import logging
import sys

from .experiment_runner import ExperimentRunner
from .config import ExperimentConfig

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


def main():
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(
        description="NL2SQL Experiment Runner",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Single experiment
  python -m src.runner --dataset spider --strategy baseline_direct --model gpt-4o-mini
  
  # With sampling
  python -m src.runner --dataset spider --strategy baseline_direct --model gpt-4o-mini --n-per-difficulty 10
  
  # Evaluate only
  python -m src.runner --evaluate-only --log log/experiments/spider_baseline_direct_gpt-4o-mini_20260208.jsonl
        """
    )
    
    # Mode selection
    mode_group = parser.add_mutually_exclusive_group(required=False)
    mode_group.add_argument("--evaluate-only", action="store_true", help="Evaluate existing log file")
    
    # Experiment parameters
    parser.add_argument("--dataset", type=str, choices=["spider", "bird", "cosql", "spider2"],
                        help="Dataset name")
    parser.add_argument("--strategy", type=str, help="Strategy name")
    parser.add_argument("--model", type=str, help="Model name")
    
    # Sampling parameters
    parser.add_argument("--n-per-difficulty", type=int, default=None,
                        help="Number of samples per difficulty")
    parser.add_argument("--difficulties", nargs="+", default=None,
                        help="Filter by difficulties (e.g., easy medium)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    
    # Runtime parameters
    parser.add_argument("--max-retries", type=int, default=3, help="Maximum retries")
    parser.add_argument("--timeout", type=int, default=120, help="Timeout per sample (seconds)")
    parser.add_argument("--no-resume", action="store_true", help="Disable resume")
    parser.add_argument("--no-auto-evaluate", action="store_true", help="Disable auto-evaluation")
    
    # Evaluation parameters
    parser.add_argument("--log", type=str, help="Log file path (for evaluate-only mode)")
    
    # Configuration files
    parser.add_argument("--config", type=str, default="config.yaml", help="Global config file")
    parser.add_argument("--path-config", type=str, default="path.yaml", help="Path config file")
    
    args = parser.parse_args()
    
    # Initialize runner
    try:
        runner = ExperimentRunner(args.config, args.path_config)
    except Exception as e:
        logger.error(f"Failed to initialize runner: {e}")
        sys.exit(1)
    
    try:
        if args.evaluate_only:
            # Evaluate-only mode
            if not args.log:
                parser.error("--evaluate-only requires --log")
            runner.evaluate_only(args.log)
        else:
            # Run experiment mode
            if not all([args.dataset, args.strategy, args.model]):
                parser.error("Experiment mode requires --dataset, --strategy, and --model")
            
            # Create experiment config
            exp_config = ExperimentConfig(
                dataset=args.dataset,
                strategy=args.strategy,
                model=args.model,
                n_per_difficulty=args.n_per_difficulty,
                difficulties=args.difficulties,
                seed=args.seed,
                max_retries=args.max_retries,
                timeout_per_sample=args.timeout,
                resume=not args.no_resume,
                auto_evaluate=not args.no_auto_evaluate
            )
            
            # Run experiment
            summary = runner.run(exp_config)
            
            # Print summary
            print("\n=== Experiment Summary ===")
            print(f"Completed: {summary['completed']}/{summary['total']}")
            print(f"Failed: {summary['failed']}")
            print(f"Elapsed: {summary['elapsed_time_ms']/1000:.1f}s")
            if 'evaluation' in summary:
                eval_data = summary['evaluation']
                print(f"Execution Accuracy: {eval_data['execution_accuracy']:.2%}")
            print(f"Log: {summary['log_path']}")
            
    except KeyboardInterrupt:
        print("\n[!] Experiment interrupted by user.")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
