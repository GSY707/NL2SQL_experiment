"""Probe agent reflection behavior on a selected subset of samples."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from datetime import datetime
from pathlib import Path

import yaml

from src.common.llm_client import UnifiedLLMClient
from src.data_loader.factory import DataLoaderFactory
from src.evaluator.evaluator import Evaluator
from src.strategies.factory import StrategyFactory


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Probe agent reflection on a subset of Spider samples")
    parser.add_argument("--dataset", default="spider", choices=["spider", "bird", "cosql", "spider2"])
    parser.add_argument("--strategy", default="agent_heuristic")
    parser.add_argument("--model", default="gemini-3-flash-preview")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--path-config", default="path.yaml")
    parser.add_argument("--sample-ids-file", required=True, help="Text file with one sample_id per line")
    parser.add_argument("--difficulty", action="append", dest="difficulties", default=None)
    parser.add_argument("--output", default=None, help="Optional JSONL output path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    with open(args.path_config, "r", encoding="utf-8") as f:
        path_config = yaml.safe_load(f)

    sample_ids = [
        line.strip()
        for line in Path(args.sample_ids_file).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sample_id_set = set(sample_ids)
    if not sample_id_set:
        raise ValueError("No sample IDs provided")

    effective_config = dict(config)
    sampling_override = dict(effective_config.get("sampling", {}))
    sampling_override["enabled"] = True
    sampling_override["n_per_difficulty"] = None
    if args.difficulties:
        sampling_override["difficulties"] = args.difficulties
    effective_config["sampling"] = sampling_override

    bundle = DataLoaderFactory.load_dataset(
        args.dataset,
        path_config,
        effective_config,
        apply_sampling=True,
    )
    samples = [sample for sample in bundle.samples if sample.sample_id in sample_id_set]
    sample_lookup = {sample.sample_id for sample in samples}
    missing = [sample_id for sample_id in sample_ids if sample_id not in sample_lookup]

    strategy = StrategyFactory.create_strategy(args.strategy, config)
    llm_client = UnifiedLLMClient(model_name=args.model, config=config)
    evaluator = Evaluator(path_config)
    adapter = evaluator._get_adapter(args.dataset)

    output_path = Path(args.output) if args.output else Path(
        f"log/experiments/{args.dataset}_{args.strategy}_{args.model}_reflection_probe_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jsonl"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stats = Counter()
    with output_path.open("w", encoding="utf-8") as out:
        for sample in samples:
            if hasattr(llm_client, "reset_conversation_log"):
                llm_client.reset_conversation_log()

            result = strategy.execute(sample, llm_client, config)
            conversation_log = list(getattr(llm_client, "conversation_log", []))

            evaluation = None
            reflection = None
            reflection_log: list[str] = []
            if result.predicted_sql:
                evaluation = adapter.evaluate_single(
                    pred_sql=result.predicted_sql,
                    gold_sql=sample.gold_sql,
                    db_id=sample.db_id,
                    db_path=sample.db_path,
                    sample_id=sample.sample_id,
                )
                if not evaluation.execution_match and hasattr(strategy, "debug_reflect_on_error"):
                    if hasattr(llm_client, "reset_conversation_log"):
                        llm_client.reset_conversation_log()
                    try:
                        reflection = strategy.debug_reflect_on_error(
                            sample=sample,
                            llm_client=llm_client,
                            strategy_config=config,
                            predicted_sql=result.predicted_sql,
                            evaluation_error=evaluation.error,
                        )
                    except Exception as exc:
                        reflection = {
                            "status": "error",
                            "error_message": str(exc),
                        }
                    reflection_log = list(getattr(llm_client, "conversation_log", []))

            record = {
                "sample_id": sample.sample_id,
                "db_id": sample.db_id,
                "question": sample.question,
                "gold_sql": sample.gold_sql,
                "predicted_sql": result.predicted_sql,
                "status": result.status,
                "evaluation": (
                    {
                        "execution_match": evaluation.execution_match,
                        "exact_match": evaluation.exact_match,
                        "error": evaluation.error,
                    }
                    if evaluation is not None
                    else None
                ),
                "reflection": reflection,
                "conversation_log": conversation_log,
                "reflection_log": reflection_log,
            }
            out.write(json.dumps(record, ensure_ascii=False) + "\n")

            stats["processed"] += 1
            if result.predicted_sql:
                stats["with_predicted_sql"] += 1
            else:
                stats["without_predicted_sql"] += 1
            if evaluation is not None and evaluation.execution_match is False:
                stats["execution_wrong"] += 1
            if reflection:
                stats["reflection_triggered"] += 1
                if reflection.get("status") == "error":
                    stats["reflection_error"] += 1
                elif reflection.get("explanation"):
                    stats["reflection_success"] += 1
                else:
                    stats["reflection_no_explanation"] += 1

    print(json.dumps({
        "output_path": str(output_path),
        "processed": stats["processed"],
        "with_predicted_sql": stats["with_predicted_sql"],
        "without_predicted_sql": stats["without_predicted_sql"],
        "execution_wrong": stats["execution_wrong"],
        "reflection_triggered": stats["reflection_triggered"],
        "reflection_success": stats["reflection_success"],
        "reflection_no_explanation": stats["reflection_no_explanation"],
        "reflection_error": stats["reflection_error"],
        "missing_sample_ids": missing,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()