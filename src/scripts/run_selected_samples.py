"""Run a strategy on an explicit sample_id subset."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.runner.config import ExperimentConfig
from src.runner.experiment_runner import ExperimentRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a single experiment on selected sample IDs")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--strategy", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--sample-ids-file", required=True)
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--path-config", default="path.yaml")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-auto-evaluate", action="store_true")
    return parser.parse_args()


def load_sample_ids(path: str) -> list[str]:
    return [
        line.strip()
        for line in Path(path).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> None:
    args = parse_args()
    sample_ids = load_sample_ids(args.sample_ids_file)
    if not sample_ids:
        raise ValueError("No sample IDs found in sample-ids file")

    runner = ExperimentRunner(args.config, args.path_config)
    summary = runner.run(
        ExperimentConfig(
            dataset=args.dataset,
            strategy=args.strategy,
            model=args.model,
            sample_ids=sample_ids,
            seed=args.seed,
            resume=args.resume,
            auto_evaluate=not args.no_auto_evaluate,
        )
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()