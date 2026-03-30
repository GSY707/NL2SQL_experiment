"""Plot ranked sample-level error rates stacked by strategy and sectioned by model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.scripts.plot_sample_error_rates_fresh_common import (
    build_ranked_rows_by_model_section,
    filter_zero_error_rows,
    plot_ranked_error_rates_by_strategy_model_sections,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot fresh-run sample error rates stacked by strategy and sectioned by model"
    )
    parser.add_argument("--reports", nargs="+", required=True, help="Fresh run report JSON files")
    parser.add_argument("--backfill", required=True, help="Fresh-run reflection backfill JSONL")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--path-config", default="path.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = build_ranked_rows_by_model_section(
        report_paths=args.reports,
        backfill_path=args.backfill,
        config_path=args.config,
        path_config_path=args.path_config,
    )
    rows, hidden_zero_error_count = filter_zero_error_rows(rows)

    output_json_path = Path(args.output_json)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_ranked_error_rates_by_strategy_model_sections(
        rows,
        Path(args.output),
        hidden_zero_error_count=hidden_zero_error_count,
    )

    print(
        json.dumps(
            {
                "output": args.output,
                "output_json": args.output_json,
                "sample_count": len(rows),
                "hidden_zero_error_count": hidden_zero_error_count,
                "top5": rows[:5],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()