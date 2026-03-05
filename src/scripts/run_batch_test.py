"""
Batch End-to-End Test Script

Runs experiments across all datasets × all models with 100 samples each.
Uses concurrent execution for different models on the same dataset.

Usage:
    python -m src.scripts.run_batch_test [--samples 100] [--dry-run]
"""

import argparse
import json
import os
import sys
import time
import logging
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed

# Add project root to path
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.runner.experiment_runner import ExperimentRunner
from src.runner.config import ExperimentConfig

logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)

# Configuration
DATASETS = ["spider", "bird", "cosql"]  # spider2 excluded (data format mismatch)
MODELS = ["deepseek-chat", "gpt-4o-mini", "gemini-2.0-flash-lite"]
STRATEGY = "baseline_direct"
SEED = 42


def run_single_experiment(
    runner: ExperimentRunner,
    dataset: str,
    model: str,
    n_samples: int,
    strategy: str = STRATEGY
) -> dict:
    """Run a single experiment and return results."""
    exp_id = f"{dataset}/{strategy}/{model}"
    logger.info(f"[START] {exp_id}")
    start = time.time()
    
    try:
        exp_config = ExperimentConfig(
            dataset=dataset,
            strategy=strategy,
            model=model,
            n_per_difficulty=n_samples,
            seed=SEED,
            max_retries=3,
            timeout_per_sample=120,
            resume=True,
            auto_evaluate=True
        )
        
        summary = runner.run(exp_config)
        elapsed = time.time() - start
        
        result = {
            "dataset": dataset,
            "model": model,
            "strategy": strategy,
            "status": "completed",
            "total": summary.get("total", 0),
            "completed": summary.get("completed", 0),
            "failed": summary.get("failed", 0),
            "elapsed_seconds": round(elapsed, 1),
            "log_path": summary.get("log_path", ""),
        }
        
        if "evaluation" in summary:
            eval_data = summary["evaluation"]
            result["execution_accuracy"] = round(eval_data.get("execution_accuracy", 0), 4)
            result["exact_match_accuracy"] = round(eval_data.get("exact_match_accuracy", 0), 4) if eval_data.get("exact_match_accuracy") is not None else None
            result["by_difficulty"] = eval_data.get("by_difficulty", {})
        else:
            result["execution_accuracy"] = None
            result["evaluation_error"] = summary.get("evaluation_error", "Unknown")
        
        logger.info(f"[DONE] {exp_id} — Exec Acc: {result.get('execution_accuracy', 'N/A')}, Time: {elapsed:.1f}s")
        return result
        
    except Exception as e:
        elapsed = time.time() - start
        logger.error(f"[FAIL] {exp_id} — {e}")
        import traceback
        traceback.print_exc()
        return {
            "dataset": dataset,
            "model": model,
            "strategy": strategy,
            "status": "error",
            "error": str(e),
            "elapsed_seconds": round(elapsed, 1),
        }


def generate_report(results: list[dict], output_path: str):
    """Generate a markdown accuracy report."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    
    lines = [
        f"# NL2SQL 端到端测试报告",
        f"",
        f"**生成时间**: {timestamp}",
        f"**策略**: {STRATEGY}",
        f"**每数据集采样数**: 100 samples/difficulty (随机种子: {SEED})",
        f"",
        f"## 总览",
        f"",
        f"| 数据集 | 模型 | 样本数 | 完成数 | 执行准确率 (Exec Acc) | 精确匹配率 (EM) | 用时(s) | 状态 |",
        f"|--------|------|--------|--------|----------------------|-----------------|---------|------|",
    ]
    
    for r in sorted(results, key=lambda x: (x["dataset"], x["model"])):
        if r["status"] == "completed":
            exec_acc = f"{r['execution_accuracy']:.2%}" if r.get('execution_accuracy') is not None else "N/A"
            em_acc = f"{r['exact_match_accuracy']:.2%}" if r.get('exact_match_accuracy') is not None else "—"
            lines.append(
                f"| {r['dataset']} | {r['model']} | {r.get('total', '?')} | {r.get('completed', '?')} | {exec_acc} | {em_acc} | {r['elapsed_seconds']} | ✅ |"
            )
        else:
            lines.append(
                f"| {r['dataset']} | {r['model']} | — | — | — | — | {r.get('elapsed_seconds', '?')} | ❌ {r.get('error', 'unknown')[:30]} |"
            )
    
    # Per-dataset summary
    lines.extend([
        f"",
        f"## 按数据集汇总",
        f"",
    ])
    
    for dataset in DATASETS:
        dataset_results = [r for r in results if r["dataset"] == dataset and r["status"] == "completed"]
        if dataset_results:
            lines.append(f"### {dataset.upper()}")
            lines.append(f"")
            lines.append(f"| 模型 | 执行准确率 | 样本数 | 用时(s) |")
            lines.append(f"|------|-----------|--------|---------|")
            for r in dataset_results:
                exec_acc = f"{r['execution_accuracy']:.2%}" if r.get('execution_accuracy') is not None else "N/A"
                lines.append(f"| {r['model']} | {exec_acc} | {r.get('total', '?')} | {r['elapsed_seconds']} |")
            
            # Difficulty breakdown if available
            for r in dataset_results:
                if r.get("by_difficulty"):
                    lines.append(f"")
                    lines.append(f"**{r['model']}** 按难度:")
                    lines.append(f"")
                    lines.append(f"| 难度 | 数量 | 准确率 |")
                    lines.append(f"|------|------|--------|")
                    for diff, metrics in sorted(r["by_difficulty"].items()):
                        lines.append(f"| {diff} | {metrics.get('count', '?')} | {metrics.get('execution_accuracy', 0):.2%} |")
            
            lines.append(f"")
    
    # Write report
    report_content = "\n".join(lines)
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(report_content)
    
    # Also save raw results as JSON
    json_path = output_path.replace(".md", ".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Report saved to {output_path}")
    logger.info(f"Raw results saved to {json_path}")
    
    # Print summary to console
    print("\n" + "=" * 60)
    print(report_content)
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Batch E2E Test")
    parser.add_argument("--samples", type=int, default=100, help="Samples per difficulty level")
    parser.add_argument("--dry-run", action="store_true", help="Print plan without running")
    parser.add_argument("--parallel-models", type=int, default=1, 
                        help="Number of models to run in parallel per dataset (default: 1, sequential)")
    args = parser.parse_args()
    
    total_experiments = len(DATASETS) * len(MODELS)
    print(f"\n=== NL2SQL Batch E2E Test ===")
    print(f"Datasets: {DATASETS}")
    print(f"Models: {MODELS}")
    print(f"Strategy: {STRATEGY}")
    print(f"Samples per difficulty: {args.samples}")
    print(f"Total experiments: {total_experiments}")
    print(f"Parallel models: {args.parallel_models}")
    print()
    
    if args.dry_run:
        for ds in DATASETS:
            for model in MODELS:
                print(f"  [PLAN] {ds} / {STRATEGY} / {model}")
        print("\n(Dry run — no experiments executed)")
        return
    
    # Initialize runner
    runner = ExperimentRunner("config.yaml", "path.yaml")
    
    all_results = []
    total_start = time.time()
    
    for dataset in DATASETS:
        print(f"\n--- Dataset: {dataset} ---")
        
        if args.parallel_models > 1:
            # Run models in parallel for this dataset
            with ThreadPoolExecutor(max_workers=args.parallel_models) as executor:
                futures = {}
                for model in MODELS:
                    future = executor.submit(
                        run_single_experiment, runner, dataset, model, args.samples
                    )
                    futures[future] = (dataset, model)
                
                for future in as_completed(futures):
                    result = future.result()
                    all_results.append(result)
        else:
            # Sequential execution
            for model in MODELS:
                result = run_single_experiment(runner, dataset, model, args.samples)
                all_results.append(result)
    
    total_elapsed = time.time() - total_start
    print(f"\n=== All experiments complete in {total_elapsed:.1f}s ===")
    
    # Generate report
    report_path = os.path.join("log", "reports", f"e2e_test_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md")
    generate_report(all_results, report_path)


if __name__ == "__main__":
    main()
