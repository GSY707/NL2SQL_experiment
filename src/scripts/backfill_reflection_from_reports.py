"""Backfill reflection records from historical report/log outputs."""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.common.llm_client import UnifiedLLMClient
from src.data_loader.factory import DataLoaderFactory
from src.data_loader.models import Sample
from src.evaluator.evaluator import Evaluator
from src.scripts.run_batch_test import PROVIDER_CONCURRENCY, get_concurrency_group, get_provider
from src.strategies.factory import StrategyFactory


@dataclass
class BackfillTarget:
    source_report: str
    log_path: str
    dataset: str
    strategy: str
    model: str
    sample_id: str
    predicted_sql: str
    evaluation_error: str | None
    question: str | None
    db_id: str | None
    had_reflection: bool


def target_identity(dataset: str, strategy: str, model: str, sample_id: str) -> str:
    return "::".join([dataset or "", strategy or "", model or "", sample_id or ""])


def get_concurrency_limit(model_name: str) -> int:
    provider = get_provider(model_name)
    return max(1, int(PROVIDER_CONCURRENCY.get(provider, 3)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Backfill reflection for wrong predictions referenced by historical reports"
    )
    parser.add_argument(
        "--reports",
        nargs="+",
        required=True,
        help="One or more report JSON files produced by run_batch_test",
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--path-config", default="path.yaml")
    parser.add_argument("--output", default=None, help="JSONL path for backfill results")
    parser.add_argument("--dataset", action="append", dest="datasets", default=None)
    parser.add_argument("--strategy", action="append", dest="strategies", default=None)
    parser.add_argument("--model", action="append", dest="models", default=None)
    parser.add_argument(
        "--include-existing-reflection",
        action="store_true",
        help="Also re-run samples that already contain reflection data",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on the number of target samples processed",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Only discover targets and print a summary without calling the LLM",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume from an existing output file by skipping sample_ids already written",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Optional cap on worker threads for reflection backfill",
    )
    parser.add_argument(
        "--reflection-model-override",
        default=None,
        help="Optional model name to use for all reflection calls instead of each record's original model",
    )
    return parser.parse_args()


def load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    return Path(project_root) / path


def build_full_dataset_config(config: dict[str, Any]) -> dict[str, Any]:
    effective_config = dict(config)
    sampling_override = dict(effective_config.get("sampling", {}))
    sampling_override["enabled"] = False
    sampling_override["n_per_difficulty"] = None
    sampling_override["difficulties"] = None
    effective_config["sampling"] = sampling_override
    return effective_config


def is_reflection_enabled(strategy_name: str, config: dict[str, Any]) -> bool:
    if strategy_name == "agent_heuristic":
        return bool(
            config.get("strategies", {}).get("agent_heuristic", {}).get("enable_debug_reflection", True)
        )
    return bool(
        config.get("strategies", {}).get(strategy_name, {}).get("enable_debug_reflection", False)
    )


def should_include_entry(entry: dict[str, Any], args: argparse.Namespace) -> bool:
    if args.datasets and entry.get("dataset") not in args.datasets:
        return False
    if args.strategies and entry.get("strategy") not in args.strategies:
        return False
    if args.models and entry.get("model") not in args.models:
        return False
    return True


def extract_targets_from_log(
    report_path: str,
    report_entry: dict[str, Any],
    include_existing_reflection: bool,
) -> list[BackfillTarget]:
    log_path_str = report_entry.get("log_path")
    if not log_path_str:
        return []

    log_path = resolve_path(log_path_str)
    if not log_path.exists():
        return []

    latest_by_sample: dict[str, dict[str, Any]] = {}
    with log_path.open("r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line:
                continue
            record = json.loads(line)
            sample_id = record.get("sample_id")
            if not sample_id:
                continue
            latest_by_sample[sample_id] = record

    targets: list[BackfillTarget] = []
    for sample_id, record in latest_by_sample.items():
        output = record.get("output") or {}
        reflection = output.get("reflection")
        predicted_sql = output.get("predicted_sql") or output.get("final_answer_sql")

        if not predicted_sql:
            continue
        if reflection and not include_existing_reflection:
            continue

        targets.append(
            BackfillTarget(
                source_report=report_path,
                log_path=log_path_str,
                dataset=report_entry["dataset"],
                strategy=report_entry["strategy"],
                model=report_entry["model"],
                sample_id=sample_id,
                predicted_sql=predicted_sql,
                evaluation_error=(output.get("evaluation") or {}).get("error"),
                question=record.get("question"),
                db_id=record.get("db_id"),
                had_reflection=bool(reflection),
            )
        )

    return targets


def discover_targets(args: argparse.Namespace) -> list[BackfillTarget]:
    discovered: list[BackfillTarget] = []
    seen_keys: set[tuple[str, str, str, str]] = set()

    for report_path_str in args.reports:
        report_path = resolve_path(report_path_str)
        with report_path.open("r", encoding="utf-8") as f:
            report_entries = json.load(f)

        for entry in report_entries:
            if not should_include_entry(entry, args):
                continue
            for target in extract_targets_from_log(
                report_path=str(report_path),
                report_entry=entry,
                include_existing_reflection=args.include_existing_reflection,
            ):
                dedupe_key = (target.dataset, target.strategy, target.model, target.sample_id)
                if dedupe_key in seen_keys:
                    continue
                seen_keys.add(dedupe_key)
                discovered.append(target)

    discovered.sort(key=lambda item: (item.dataset, item.strategy, item.model, item.sample_id))
    if args.limit is not None:
        return discovered[: max(0, args.limit)]
    return discovered


def load_samples_by_dataset(
    datasets: set[str],
    path_config: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, dict[str, Sample]]:
    sample_maps: dict[str, dict[str, Sample]] = {}
    effective_config = build_full_dataset_config(config)
    for dataset in datasets:
        bundle = DataLoaderFactory.load_dataset(
            dataset,
            path_config,
            effective_config,
            apply_sampling=False,
        )
        sample_maps[dataset] = {sample.sample_id: sample for sample in bundle.samples}
    return sample_maps


def default_output_path() -> Path:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return Path(project_root) / "log" / "experiments" / f"reflection_backfill_{timestamp}.jsonl"


def load_completed_sample_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    completed: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            sample_id = record.get("sample_id")
            if sample_id:
                completed.add(
                    target_identity(
                        str(record.get("dataset") or ""),
                        str(record.get("strategy") or ""),
                        str(record.get("model") or ""),
                        str(sample_id),
                    )
                )
    return completed


def evaluate_targets(
    targets: list[BackfillTarget],
    sample_maps: dict[str, dict[str, Sample]],
    evaluator: Evaluator,
) -> tuple[list[tuple[BackfillTarget, Any]], Counter]:
    evaluated_targets: list[tuple[BackfillTarget, Any]] = []
    stats = Counter()

    for target in targets:
        sample = sample_maps.get(target.dataset, {}).get(target.sample_id)
        if sample is None:
            stats["missing_sample"] += 1
            continue

        adapter = evaluator._get_adapter(target.dataset)
        evaluation = adapter.evaluate_single(
            pred_sql=target.predicted_sql,
            gold_sql=sample.gold_sql,
            db_id=sample.db_id,
            db_path=sample.db_path,
            sample_id=sample.sample_id,
        )
        if evaluation.execution_match is False:
            evaluated_targets.append((target, evaluation))
            stats["execution_wrong"] += 1
        else:
            stats["execution_correct"] += 1

    return evaluated_targets, stats


def process_target(
    target: BackfillTarget,
    refreshed_eval: Any,
    sample_maps: dict[str, dict[str, Sample]],
    config: dict[str, Any],
    reflection_model_override: str | None,
) -> dict[str, Any]:
    sample = sample_maps.get(target.dataset, {}).get(target.sample_id)
    if sample is None:
        return {
            "dataset": target.dataset,
            "strategy": target.strategy,
            "model": target.model,
            "reflection_model": reflection_model_override or target.model,
            "sample_id": target.sample_id,
            "status": "missing_sample",
            "source_report": target.source_report,
            "source_log_path": target.log_path,
        }

    strategy = StrategyFactory.create_strategy(target.strategy, config)
    reflection_model = reflection_model_override or target.model
    llm_client = UnifiedLLMClient(model_name=reflection_model, config=config)

    if hasattr(llm_client, "reset_conversation_log"):
        llm_client.reset_conversation_log()

    reflection = None
    reflection_log: list[str] = []
    status = "ok"
    error_message = None
    try:
        reflection = strategy.debug_reflect_on_error(
            sample=sample,
            llm_client=llm_client,
            strategy_config=config,
            predicted_sql=target.predicted_sql,
            evaluation_error=target.evaluation_error,
        )
        reflection_log = list(getattr(llm_client, "conversation_log", []))
    except Exception as exc:
        status = "error"
        error_message = str(exc)

    return {
        "dataset": target.dataset,
        "strategy": target.strategy,
        "model": target.model,
        "reflection_model": reflection_model,
        "sample_id": target.sample_id,
        "db_id": sample.db_id,
        "question": sample.question,
        "gold_sql": sample.gold_sql,
        "predicted_sql": target.predicted_sql,
        "source_report": target.source_report,
        "source_log_path": target.log_path,
        "status": status,
        "error_message": error_message,
        "evaluation": {
            "execution_match": refreshed_eval.execution_match,
            "exact_match": refreshed_eval.exact_match,
            "error": refreshed_eval.error,
        },
        "reflection": reflection,
        "reflection_log": reflection_log,
        "had_reflection": target.had_reflection,
        "timestamp": datetime.now().isoformat(),
    }


def read_backfill_rows(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def run_reflection_backfill_targets(
    *,
    targets: list[BackfillTarget],
    config: dict[str, Any],
    path_config: dict[str, Any],
    output_path: Path,
    resume: bool = False,
    max_workers: int | None = None,
    reflection_model_override: str | None = None,
) -> dict[str, Any]:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    enabled_targets = [
        target for target in targets
        if is_reflection_enabled(target.strategy, config)
    ]

    sample_maps = load_samples_by_dataset(
        {target.dataset for target in enabled_targets},
        path_config,
        config,
    )
    evaluator = Evaluator(path_config)
    evaluated_targets, evaluation_stats = evaluate_targets(enabled_targets, sample_maps, evaluator)

    completed_sample_ids = load_completed_sample_ids(output_path) if resume else set()
    if completed_sample_ids:
        evaluated_targets = [
            (target, refreshed_eval)
            for target, refreshed_eval in evaluated_targets
            if target_identity(target.dataset, target.strategy, target.model, target.sample_id)
            not in completed_sample_ids
        ]

    if not evaluated_targets:
        return {
            "output_path": str(output_path),
            "discovered_count": len(targets),
            "enabled_count": len(enabled_targets),
            "target_count": 0,
            "resumed_existing": len(completed_sample_ids),
            "max_workers": 0,
            "processed": 0,
            "missing_sample": 0,
            "execution_correct": evaluation_stats["execution_correct"],
            "execution_wrong": evaluation_stats["execution_wrong"],
            "reflection_success": 0,
            "reflection_no_explanation": 0,
            "reflection_missing": 0,
            "error": 0,
            "rows": read_backfill_rows(output_path),
        }

    stats = Counter()
    file_lock = threading.Lock()

    concurrency_groups = {
        get_concurrency_group(reflection_model_override or target.model)
        for target, _ in evaluated_targets
    }
    concurrency_semaphores: dict[str, threading.Semaphore] = {}
    for group in concurrency_groups:
        if group.startswith("gemini::"):
            model_name = group.split("::", 1)[1]
            concurrency_semaphores[group] = threading.Semaphore(get_concurrency_limit(model_name))
        else:
            group_model = group.split("::", 1)[-1] if "::" in group else group
            concurrency_semaphores[group] = threading.Semaphore(get_concurrency_limit(group_model))

    resolved_max_workers = max_workers or max(
        1,
        sum(semaphore._value for semaphore in concurrency_semaphores.values()),
    )

    def run_with_limit(target: BackfillTarget, refreshed_eval: Any) -> dict[str, Any]:
        reflection_model = reflection_model_override or target.model
        group = get_concurrency_group(reflection_model)
        semaphore = concurrency_semaphores[group]
        semaphore.acquire()
        try:
            return process_target(target, refreshed_eval, sample_maps, config, reflection_model_override)
        finally:
            semaphore.release()

    mode = "a" if output_path.exists() and resume else "w"
    with output_path.open(mode, encoding="utf-8") as out:
        with ThreadPoolExecutor(max_workers=resolved_max_workers) as executor:
            futures = [
                executor.submit(run_with_limit, target, refreshed_eval)
                for target, refreshed_eval in evaluated_targets
            ]
            for future in as_completed(futures):
                record = future.result()
                with file_lock:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()

                stats["processed"] += 1
                if record.get("status") == "missing_sample":
                    stats["missing_sample"] += 1
                elif record.get("status") == "error":
                    stats["error"] += 1
                else:
                    reflection = record.get("reflection")
                    if reflection and reflection.get("explanation"):
                        stats["reflection_success"] += 1
                    elif reflection is None:
                        stats["reflection_missing"] += 1
                    else:
                        stats["reflection_no_explanation"] += 1

    return {
        "output_path": str(output_path),
        "discovered_count": len(targets),
        "enabled_count": len(enabled_targets),
        "target_count": len(evaluated_targets),
        "resumed_existing": len(completed_sample_ids),
        "max_workers": resolved_max_workers,
        "processed": stats["processed"],
        "missing_sample": stats["missing_sample"],
        "execution_correct": evaluation_stats["execution_correct"],
        "execution_wrong": evaluation_stats["execution_wrong"],
        "reflection_success": stats["reflection_success"],
        "reflection_no_explanation": stats["reflection_no_explanation"],
        "reflection_missing": stats["reflection_missing"],
        "error": stats["error"],
        "rows": read_backfill_rows(output_path),
    }


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    path_config = load_yaml(args.path_config)

    targets = discover_targets(args)

    enabled_targets = [
        target for target in targets
        if is_reflection_enabled(target.strategy, config)
    ]
    sample_maps = load_samples_by_dataset({target.dataset for target in enabled_targets}, path_config, config)
    evaluator = Evaluator(path_config)
    evaluated_targets, evaluation_stats = evaluate_targets(enabled_targets, sample_maps, evaluator)

    counts = Counter()
    for target, _evaluation in evaluated_targets:
        counts[(target.dataset, target.strategy, target.model)] += 1

    if args.dry_run:
        print(
            json.dumps(
                {
                    "mode": "dry_run",
                    "discovered_count": len(targets),
                    "enabled_count": len(enabled_targets),
                    "target_count": len(evaluated_targets),
                    "execution_correct": evaluation_stats["execution_correct"],
                    "execution_wrong": evaluation_stats["execution_wrong"],
                    "missing_sample": evaluation_stats["missing_sample"],
                    "targets_by_run": [
                        {
                            "dataset": dataset,
                            "strategy": strategy,
                            "model": model,
                            "count": count,
                        }
                        for (dataset, strategy, model), count in sorted(counts.items())
                    ],
                    "sample_ids": [target.sample_id for target, _evaluation in evaluated_targets],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    if not evaluated_targets:
        print(json.dumps({"target_count": 0, "output_path": None}, ensure_ascii=False, indent=2))
        return

    output_path = resolve_path(args.output) if args.output else default_output_path()
    print(
        json.dumps(
            run_reflection_backfill_targets(
                targets=targets,
                config=config,
                path_config=path_config,
                output_path=output_path,
                resume=args.resume,
                max_workers=args.max_workers,
                reflection_model_override=args.reflection_model_override,
            ),
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()