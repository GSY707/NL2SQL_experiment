"""Plot ranked sample-level error rates for a fresh run, stacked by high-level mechanisms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.scripts.plot_sample_error_rates_fresh_common import build_ranked_rows, filter_zero_error_rows, plot_ranked_error_rates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot fresh-run sample error rates stacked by high-level mechanisms")
    parser.add_argument("--reports", nargs="+", required=True, help="Fresh run report JSON files")
    parser.add_argument("--backfill", required=True, help="Fresh-run reflection backfill JSONL")
    parser.add_argument("--analysis-input", required=True, help="Fresh-run sample_analysis_canonical.jsonl")
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--path-config", default="path.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--output-json", required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = build_ranked_rows(
        report_paths=args.reports,
        backfill_path=args.backfill,
        analysis_input_path=args.analysis_input,
        config_path=args.config,
        path_config_path=args.path_config,
        stack_by="mechanism",
    )
    rows, hidden_zero_error_count = filter_zero_error_rows(rows)

    output_json_path = Path(args.output_json)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_ranked_error_rates(
        rows,
        Path(args.output),
        stack_by="mechanism",
        hidden_zero_error_count=hidden_zero_error_count,
        section_by="difficulty",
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