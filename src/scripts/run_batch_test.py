"""
Batch End-to-End Test Script

Runs experiments across all datasets × models × strategies.
Uses a group-aware scheduler so per-model/provider limits do not block the
global worker pool with tasks that are only waiting for capacity.

Usage:
    python -m src.scripts.run_batch_test [--samples 100] [--dry-run]
    python -m src.scripts.run_batch_test --strategies baseline_direct baseline_fewshot
    python -m src.scripts.run_batch_test --models deepseek-chat LongCat-Flash-Lite --batch
"""

import argparse
import json
import os
import sys
import time
import logging
from datetime import datetime
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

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

# ============================================================
# Configuration
# ============================================================
#
# Supported Datasets:
#   spider, bird, cosql
#   (spider2 excluded due to data format constraints)
#
# Supported Models (by provider):
#   Provider      | Model Name                      | Notes
#   ------------- | ------------------------------- | ---------------------------
#   DeepSeek      | deepseek-chat                   | DeepSeek V3
#   VectorEngine  | gpt-4o-mini                     | OpenAI via VectorEngine
#   Gemini        | gemini-2.0-flash-lite           | Vertex AI
#   Gemini        | gemini-2.0-flash                | Vertex AI
#   Gemini        | gemini-2.5-flash-lite           | Vertex AI
#   Gemini        | gemini-3-flash-preview          | Vertex AI, verified working
#   Gemini        | gemini-3-pro-preview            | Vertex AI, verified working
#   Gemini        | gemini-3.1-flash-lite-preview   | Vertex AI
#   LongCat       | LongCat-Flash-Lite              |
#   LongCat       | LongCat-Flash-Chat              |
#   LongCat       | LongCat-Flash-Thinking          | Reasoning mode
#   LongCat       | LongCat-Flash-Thinking-2601     | Reasoning mode
#
# Supported Strategies:
#   Name                 | Description
#   -------------------- | ------------------------------------------
#   baseline_direct      | Zero-shot direct generation
#   baseline_fewshot     | Fixed few-shot examples
#   self_correction      | Iterative self-correction with exec feedback
#   baseline_fewshot_pro | Dynamic few-shot example selection
#   workflow             | Three-phase reasoning (analyze→generate→verify)
#   agent_heuristic      | Tool-using agent (execute_sql, inspect_values)
#   agent_multi_role     | Multi-role agent collaboration
#   framework_vanna      | Vanna RAG framework integration
#
# ============================================================

DATASETS = ["spider"]
MODELS = ["gemini-2.0-flash-lite"]
STRATEGIES = ["baseline_direct"]
SEED = 42

# Per-provider concurrency limits
# Tested 2026-03-16 with test/test_rate_limits.py.
# Gemini hits 429 RESOURCE_EXHAUSTED at concurrency ~8; others are fine up to 15.
# Values below are provider-wide for non-Gemini providers.
# Gemini is handled separately as a per-model concurrency cap because late-stage
# runs would otherwise concentrate too many threads on the single remaining model.
PROVIDER_CONCURRENCY = {
    "deepseek":     10,
    "longcat":      10,
    "vectorengine": 10,
    "gemini":        1,   # Applied per Gemini model by default
}
# Batch mode multiplier (capped by provider ceiling to avoid 429s)
BATCH_CONCURRENCY_MULTIPLIER = 1.5
DEFAULT_CONCURRENCY_FALLBACK = 3


def get_provider(model_name: str) -> str:
    """Determine the LLM provider from model name."""
    model_lower = model_name.lower()
    if "longcat" in model_lower:
        return "longcat"
    elif "gemini" in model_lower:
        return "gemini"
    elif "deepseek" in model_lower:
        return "deepseek"
    else:
        return "vectorengine"


def get_concurrency_group(model_name: str) -> str:
    """Return the concurrency group key for a model."""
    provider = get_provider(model_name)
    if provider == "gemini":
        return f"gemini::{model_name}"
    return provider


def get_group_concurrency_limit(
    concurrency_group: str,
    provider_limits: dict[str, int],
    gemini_model_workers: int,
) -> int:
    """Return the concurrency limit for a scheduling group."""
    provider = concurrency_group.split("::", 1)[0]
    if provider == "gemini":
        return gemini_model_workers
    return provider_limits.get(provider, DEFAULT_CONCURRENCY_FALLBACK)


def build_group_limits(
    models: list[str],
    provider_limits: dict[str, int],
    gemini_model_workers: int,
) -> dict[str, int]:
    """Build concurrency limits for all groups present in the run."""
    groups = {get_concurrency_group(model) for model in models}
    return {
        group: get_group_concurrency_limit(group, provider_limits, gemini_model_workers)
        for group in sorted(groups)
    }


def select_next_experiment_index(
    pending_experiments: list[tuple[str, str, str]],
    active_by_group: dict[str, int],
    group_limits: dict[str, int],
) -> int | None:
    """Return the first experiment index whose group still has capacity."""
    for index, (_dataset, model, _strategy) in enumerate(pending_experiments):
        group = get_concurrency_group(model)
        if active_by_group[group] < group_limits[group]:
            return index
    return None


def compute_default_max_workers(group_limits: dict[str, int], total_experiments: int) -> int:
    """Use total group capacity as the default global worker count."""
    return min(total_experiments, max(1, sum(group_limits.values())))


def run_single_experiment(
    runner: ExperimentRunner,
    dataset: str,
    model: str,
    strategy: str,
    task_id: str | None,
    n_samples: int,
    difficulties: list[str] | None,
    resume: bool,
) -> dict:
    """Run a single experiment."""
    exp_id = f"{dataset}/{strategy}/{model}"
    logger.info(f"[QUEUED] {exp_id}")

    start = time.time()

    try:
        logger.info(f"[START] {exp_id}")

        if not resume:
            log_path = runner.log_writer.get_log_path(dataset, strategy, model, task_id=task_id)
            if os.path.exists(log_path):
                os.remove(log_path)
                logger.info(f"[RESET] Removed existing log for clean rerun: {log_path}")

        exp_config = ExperimentConfig(
            dataset=dataset,
            strategy=strategy,
            model=model,
            task_id=task_id,
            n_per_difficulty=n_samples,
            difficulties=difficulties,
            seed=SEED,
            max_retries=3,
            timeout_per_sample=120,
            resume=resume,
            auto_evaluate=True,
        )

        summary = runner.run(exp_config)
        elapsed = time.time() - start

        total = summary.get("total", 0)
        completed = summary.get("completed", 0)
        failed = summary.get("failed", 0)
        skipped = summary.get("skipped", 0)

        if completed > 0 and failed == 0:
            run_status = "completed"
        elif completed > 0 and failed > 0:
            run_status = "partial"
        elif failed > 0 and completed == 0:
            run_status = "failed"
        elif skipped == total and total > 0:
            run_status = "skipped"
        else:
            run_status = "completed"

        result = {
            "dataset": dataset,
            "model": model,
            "strategy": strategy,
            "task_id": task_id,
            "status": run_status,
            "total": total,
            "completed": completed,
            "failed": failed,
            "skipped": skipped,
            "elapsed_seconds": round(elapsed, 1),
            "log_path": summary.get("log_path", ""),
            "total_input_tokens": summary.get("run_total_input_tokens", 0),
            "total_output_tokens": summary.get("run_total_output_tokens", 0),
            "total_thinking_tokens": summary.get("run_total_thinking_tokens", 0),
            "reflection_input_tokens": summary.get("run_reflection_input_tokens", 0),
            "reflection_output_tokens": summary.get("run_reflection_output_tokens", 0),
            "reflection_thinking_tokens": summary.get("run_reflection_thinking_tokens", 0),
        }

        if "evaluation" in summary:
            eval_data = summary["evaluation"]
            result["execution_accuracy"] = round(eval_data.get("execution_accuracy", 0), 4)
            result["exact_match_accuracy"] = (
                round(eval_data.get("exact_match_accuracy", 0), 4)
                if eval_data.get("exact_match_accuracy") is not None
                else None
            )
            result["by_difficulty"] = eval_data.get("by_difficulty", {})
        else:
            result["execution_accuracy"] = None
            result["evaluation_error"] = summary.get("evaluation_error", "Unknown")

        # Backward-compatible fallback for older runner outputs.
        if (
            result["total_input_tokens"] == 0
            and result["total_output_tokens"] == 0
            and result.get("completed", 0) > 0
            and result.get("log_path")
            and os.path.exists(result["log_path"])
        ):
            total_in, total_out, total_think, r_in, r_out, r_think = _aggregate_tokens_from_log(result["log_path"])
            result["total_input_tokens"] = total_in
            result["total_output_tokens"] = total_out
            result["total_thinking_tokens"] = total_think
            result["reflection_input_tokens"] = r_in
            result["reflection_output_tokens"] = r_out
            result["reflection_thinking_tokens"] = r_think

        logger.info(
            f"[DONE] {exp_id} — Exec Acc: {result.get('execution_accuracy', 'N/A')}, "
            f"Time: {elapsed:.1f}s, Tokens: {result['total_input_tokens']}in/{result['total_output_tokens']}out"
        )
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
            "task_id": task_id,
            "status": "error",
            "error": str(e),
            "elapsed_seconds": round(elapsed, 1),
        }


def run_experiments(
    runner: ExperimentRunner,
    experiments: list[tuple[str, str, str]],
    task_id: str | None,
    n_samples: int,
    difficulties: list[str] | None,
    resume: bool,
    max_workers: int,
    total_experiments: int,
    group_limits: dict[str, int],
) -> list[dict]:
    """Run experiments with global workers and per-group capacity awareness."""
    pending_experiments = list(experiments)
    active_by_group = {group: 0 for group in group_limits}
    all_results: list[dict] = []
    finished = 0

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures: dict = {}

        while pending_experiments or futures:
            while pending_experiments and len(futures) < max_workers:
                next_index = select_next_experiment_index(
                    pending_experiments,
                    active_by_group,
                    group_limits,
                )
                if next_index is None:
                    break

                dataset, model, strategy = pending_experiments.pop(next_index)
                group = get_concurrency_group(model)
                active_by_group[group] += 1

                future = executor.submit(
                    run_single_experiment,
                    runner,
                    dataset,
                    model,
                    strategy,
                    task_id,
                    n_samples,
                    difficulties,
                    resume,
                )
                futures[future] = (dataset, strategy, model, group)

            if not futures:
                raise RuntimeError(
                    "No schedulable experiments are able to start. "
                    "Check concurrency settings for zero-capacity groups."
                )

            done, _pending = wait(list(futures.keys()), return_when=FIRST_COMPLETED)
            for future in done:
                dataset, strategy, model, group = futures.pop(future)
                active_by_group[group] = max(0, active_by_group[group] - 1)

                try:
                    result = future.result()
                except Exception as exc:
                    logger.exception("[FAIL] %s/%s/%s — uncaught scheduler exception", dataset, strategy, model)
                    result = {
                        "dataset": dataset,
                        "model": model,
                        "strategy": strategy,
                        "task_id": task_id,
                        "status": "error",
                        "error": str(exc),
                        "elapsed_seconds": 0.0,
                    }

                all_results.append(result)
                finished += 1

                acc = result.get("execution_accuracy")
                acc_text = f"{acc:.2%}" if acc is not None else "N/A"
                print(
                    f"[{finished}/{total_experiments}] {dataset}/{strategy}/{model} "
                    f"-> {result.get('status', 'unknown')} "
                    f"(completed={result.get('completed', 0)}, failed={result.get('failed', 0)}, acc={acc_text})"
                )

    return all_results


def _aggregate_tokens_from_log(log_path: str) -> tuple[int, int, int, int, int, int]:
    """Read a JSONL log and sum up input/output/thinking tokens.

    Returns (main_in, main_out, main_think, ref_in, ref_out, ref_think).
    """
    total_in = 0
    total_out = 0
    total_think = 0
    ref_in = 0
    ref_out = 0
    ref_think = 0
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    metrics = record.get("output", {}).get("metrics", {})
                    total_in += metrics.get("total_input_tokens", 0)
                    total_out += metrics.get("total_output_tokens", 0)
                    total_think += metrics.get("total_thinking_tokens", 0)
                    # Reflection tokens tracked separately
                    ref = record.get("output", {}).get("reflection")
                    if isinstance(ref, dict):
                        ref_m = ref.get("metrics", {})
                        if isinstance(ref_m, dict):
                            ref_in += ref_m.get("total_input_tokens", 0)
                            ref_out += ref_m.get("total_output_tokens", 0)
                            ref_think += ref_m.get("total_thinking_tokens", 0)
                except json.JSONDecodeError:
                    continue
    except Exception:
        pass
    return total_in, total_out, total_think, ref_in, ref_out, ref_think


def generate_report(results: list[dict], output_path: str, strategies: list[str], datasets: list[str]):
    """Generate a markdown accuracy report with token statistics."""
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    status_label = {
        "completed": "✅ completed",
        "partial": "⚠️ partial",
        "failed": "❌ failed",
        "skipped": "⏭️ skipped(resume)",
    }

    lines = [
        f"# NL2SQL 端到端测试报告",
        f"",
        f"**生成时间**: {timestamp}",
        f"**策略**: {', '.join(strategies)}",
        f"**每难度采样数**: per difficulty (随机种子: {SEED})",
        f"",
        f"## 总览",
        f"",
        f"| 数据集 | 策略 | 模型 | 样本数 | 完成数 | 失败数 | 跳过数 | 执行准确率 | 精确匹配率 | Input Tokens | Output Tokens | Reflect In | Reflect Out | 用时(s) | 状态 |",
        f"|--------|------|------|--------|--------|--------|--------|-----------|-----------|-------------|--------------|-----------|------------|---------|------|",
    ]

    for r in sorted(results, key=lambda x: (x["dataset"], x["strategy"], x["model"])):
        if r["status"] != "error":
            exec_acc = f"{r['execution_accuracy']:.2%}" if r.get("execution_accuracy") is not None else "N/A"
            em_acc = f"{r['exact_match_accuracy']:.2%}" if r.get("exact_match_accuracy") is not None else "—"
            in_tok = f"{r.get('total_input_tokens', 0):,}"
            out_tok = f"{r.get('total_output_tokens', 0):,}"
            ref_in = f"{r.get('reflection_input_tokens', 0):,}"
            ref_out = f"{r.get('reflection_output_tokens', 0):,}"
            state_text = status_label.get(r["status"], r["status"])
            lines.append(
                f"| {r['dataset']} | {r['strategy']} | {r['model']} "
                f"| {r.get('total', '?')} | {r.get('completed', '?')} | {r.get('failed', '?')} | {r.get('skipped', 0)} "
                f"| {exec_acc} | {em_acc} | {in_tok} | {out_tok} | {ref_in} | {ref_out} "
                f"| {r['elapsed_seconds']} | {state_text} |"
            )
        else:
            lines.append(
                f"| {r['dataset']} | {r['strategy']} | {r['model']} "
                f"| — | — | — | — | — | — | — | — | — | — "
                f"| {r.get('elapsed_seconds', '?')} | ❌ {r.get('error', 'unknown')[:30]} |"
            )

    # Per-dataset summary
    lines.extend(["", "## 按数据集汇总", ""])

    for dataset in datasets:
        dataset_results = [r for r in results if r["dataset"] == dataset and r["status"] != "error"]
        if not dataset_results:
            continue

        lines.append(f"### {dataset.upper()}")
        lines.append(f"")
        lines.append(f"| 策略 | 模型 | 执行准确率 | 样本数 | Input Tokens | Output Tokens | Reflect In | Reflect Out | 用时(s) |")
        lines.append(f"|------|------|-----------|--------|-------------|--------------|-----------|------------|---------|")
        for r in dataset_results:
            exec_acc = f"{r['execution_accuracy']:.2%}" if r.get("execution_accuracy") is not None else "N/A"
            in_tok = f"{r.get('total_input_tokens', 0):,}"
            out_tok = f"{r.get('total_output_tokens', 0):,}"
            ref_in = f"{r.get('reflection_input_tokens', 0):,}"
            ref_out = f"{r.get('reflection_output_tokens', 0):,}"
            lines.append(
                f"| {r['strategy']} | {r['model']} | {exec_acc} "
                f"| {r.get('total', '?')} | {in_tok} | {out_tok} | {ref_in} | {ref_out} | {r['elapsed_seconds']} |"
            )

        # Difficulty breakdown
        for r in dataset_results:
            if r.get("by_difficulty"):
                lines.append(f"")
                lines.append(f"**{r['strategy']} / {r['model']}** 按难度:")
                lines.append(f"")
                lines.append(f"| 难度 | 数量 | 准确率 |")
                lines.append(f"|------|------|--------|")
                for diff, metrics in sorted(r["by_difficulty"].items()):
                    lines.append(
                        f"| {diff} | {metrics.get('count', '?')} | {metrics.get('execution_accuracy', 0):.2%} |"
                    )

        lines.append(f"")

    # Token usage summary
    lines.extend(["## Token 开销汇总", ""])
    lines.append("| 数据集 | 策略 | 模型 | Input Tokens | Output Tokens | Reflect In | Reflect Out | Total Tokens |")
    lines.append("|--------|------|------|-------------|--------------|-----------|------------|-------------|")
    for r in sorted(results, key=lambda x: (x.get("dataset", ""), x.get("strategy", ""), x.get("model", ""))):
        if r["status"] != "error":
            in_tok = r.get("total_input_tokens", 0)
            out_tok = r.get("total_output_tokens", 0)
            r_in = r.get("reflection_input_tokens", 0)
            r_out = r.get("reflection_output_tokens", 0)
            total = in_tok + out_tok + r_in + r_out
            lines.append(
                f"| {r['dataset']} | {r['strategy']} | {r['model']} "
                f"| {in_tok:,} | {out_tok:,} | {r_in:,} | {r_out:,} | {total:,} |"
            )
    lines.append("")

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

    # Print concise summary to console
    total_exp = len(results)
    ok_exp = sum(1 for r in results if r.get("status") in {"completed", "partial", "skipped"})
    failed_exp = sum(1 for r in results if r.get("status") in {"failed", "error"})
    total_completed_samples = sum(int(r.get("completed", 0)) for r in results)
    total_failed_samples = sum(int(r.get("failed", 0)) for r in results)

    print("\n" + "=" * 60)
    print("Batch report generated")
    print(f"Experiments: {total_exp} (ok={ok_exp}, failed={failed_exp})")
    print(f"Samples: completed={total_completed_samples}, failed={total_failed_samples}")
    print(f"Markdown report: {output_path}")
    print(f"Raw JSON: {json_path}")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="Batch E2E Test")
    parser.add_argument("--samples", type=int, default=100,
                        help="Samples per difficulty level")
    parser.add_argument("--dry-run", action="store_true",
                        help="Print plan without running")
    parser.add_argument("--datasets", nargs="+", default=DATASETS,
                        help=f"Datasets to test (default: {' '.join(DATASETS)})")
    parser.add_argument("--models", nargs="+", default=MODELS,
                        help="Models to test")
    parser.add_argument("--strategies", nargs="+", default=STRATEGIES,
                        help=f"Strategies to test (default: {' '.join(STRATEGIES)})")
    parser.add_argument("--difficulties", nargs="+", default=None,
                        help="Filter by difficulties (e.g., easy medium hard)")
    parser.add_argument("--max-workers", type=int, default=None,
                        help="Max total parallel workers (default: auto)")
    parser.add_argument("--gemini-model-workers", type=int, default=1,
                        help="Max concurrent experiments per Gemini model (default: 1)")
    parser.add_argument("--batch", action="store_true",
                        help="High-concurrency mode for bulk testing (not Vertex/GCP batch prediction)")
    parser.add_argument("--resume", action="store_true",
                        help="Resume from existing per-day logs (default: rerun all samples)")
    parser.add_argument("--task-id", default=None,
                        help="Stable task identifier for cross-date resume; when set, logs use task-based filenames instead of per-day filenames")
    parser.add_argument("--verbose", action="store_true",
                        help="Enable verbose module logs and per-sample progress output")
    args = parser.parse_args()

    datasets = args.datasets
    models = args.models
    strategies = args.strategies
    difficulties = args.difficulties

    if not args.verbose:
        logging.getLogger().setLevel(logging.WARNING)
        logger.setLevel(logging.INFO)
        os.environ["NL2SQL_PROGRESS_SILENT"] = "1"
        os.environ.setdefault("NL2SQL_PROGRESS_INTERVAL_SEC", "2")
        for noisy_logger in [
            "src.runner.experiment_runner",
            "src.runner.progress_tracker",
            "src.data_loader",
            "src.evaluator",
            "src.strategies",
            "google",
            "google.genai",
            "google_genai",
            "httpx",
            "httpcore",
            "urllib3",
            "vanna",
        ]:
            logging.getLogger(noisy_logger).setLevel(logging.WARNING)

    # Determine per-provider concurrency
    if args.batch:
        provider_limits = {
            p: min(int(v * BATCH_CONCURRENCY_MULTIPLIER), 15)
            for p, v in PROVIDER_CONCURRENCY.items()
        }
    else:
        provider_limits = dict(PROVIDER_CONCURRENCY)

    total_experiments = len(datasets) * len(models) * len(strategies)
    group_limits = build_group_limits(models, provider_limits, args.gemini_model_workers)
    max_workers = args.max_workers or compute_default_max_workers(group_limits, total_experiments)

    print(f"\n=== NL2SQL Batch E2E Test ===")
    print(f"Datasets:   {datasets}")
    print(f"Models:     {models}")
    print(f"Strategies: {strategies}")
    print(f"Samples per difficulty: {args.samples}")
    print(f"Difficulties: {difficulties if difficulties else 'all'}")
    print(f"Total experiments: {total_experiments}")
    print(f"Per-provider concurrency: {provider_limits}")
    print(f"Per-group concurrency: {group_limits}")
    print(f"Max workers: {max_workers}")
    print(f"Batch mode: {'ON' if args.batch else 'OFF'}")
    print(f"Resume mode: {'ON' if args.resume else 'OFF (force rerun)'}")
    print(f"Task ID: {args.task_id if args.task_id else 'none (per-day logs)'}")
    print(f"Console verbosity: {'VERBOSE' if args.verbose else 'COMPACT'}")
    if args.batch:
        print("Note: --batch only increases parallelism. Use src.scripts.run_vertex_batch_submit for true Vertex batch jobs.")
    print()

    if args.dry_run:
        for ds in datasets:
            for strat in strategies:
                for model in models:
                    provider = get_provider(model)
                    group = get_concurrency_group(model)
                    diff_text = difficulties if difficulties else "all"
                    print(
                        f"  [PLAN] {ds} / {strat} / {model} "
                        f"(provider: {provider}, group: {group}, group_limit: {group_limits[group]}, difficulties: {diff_text})"
                    )
        print(f"\n(Dry run — no experiments executed)")
        return

    # Initialize runner
    runner = ExperimentRunner("config.yaml", "path.yaml")

    # Build experiment list
    experiments = []
    for dataset in datasets:
        for strat in strategies:
            for model in models:
                experiments.append((dataset, model, strat))

    total_start = time.time()

    all_results = run_experiments(
        runner=runner,
        experiments=experiments,
        task_id=args.task_id,
        n_samples=args.samples,
        difficulties=difficulties,
        resume=args.resume,
        max_workers=max_workers,
        total_experiments=total_experiments,
        group_limits=group_limits,
    )

    total_elapsed = time.time() - total_start
    print(f"\n=== All experiments complete in {total_elapsed:.1f}s ===")

    # Generate report
    report_path = os.path.join(
        "log", "reports",
        f"e2e_test_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md",
    )
    generate_report(all_results, report_path, strategies, datasets)


if __name__ == "__main__":
    main()
