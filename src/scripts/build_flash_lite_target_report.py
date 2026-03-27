"""Build a focused Spider report for flash-lite models and selected strategies."""

from __future__ import annotations

import json
from pathlib import Path


SOURCE_REPORT = Path("log/reports/e2e_test_report_20260323_040614.json")
OUTPUT_REPORT = Path("log/reports/e2e_test_report_flash_lite_target_20260327.json")

TARGET_MODELS = [
    "gemini-2.0-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "LongCat-Flash-Lite",
]

TARGET_STRATEGIES = [
    "agent_heuristic",
    "workflow",
    "baseline_direct",
]

LONGCAT_LOGS = {
    ("spider", "agent_heuristic", "LongCat-Flash-Lite"): "log/experiments/spider_agent_heuristic_LongCat-Flash-Lite_20260327.jsonl",
    ("spider", "workflow", "LongCat-Flash-Lite"): "log/experiments/spider_workflow_LongCat-Flash-Lite_20260327.jsonl",
    ("spider", "baseline_direct", "LongCat-Flash-Lite"): "log/experiments/spider_baseline_direct_LongCat-Flash-Lite_20260327.jsonl",
}


def main() -> None:
    source_rows = json.loads(SOURCE_REPORT.read_text(encoding="utf-8"))
    payload: list[dict[str, str]] = []

    for row in source_rows:
        dataset = str(row.get("dataset") or "").strip()
        strategy = str(row.get("strategy") or "").strip()
        model = str(row.get("model") or "").strip()
        if dataset != "spider":
            continue
        if model not in TARGET_MODELS or strategy not in TARGET_STRATEGIES:
            continue
        if model == "LongCat-Flash-Lite":
            continue
        payload.append(
            {
                "dataset": dataset,
                "strategy": strategy,
                "model": model,
                "log_path": str(row.get("log_path") or ""),
                "source": str(SOURCE_REPORT),
            }
        )

    for (dataset, strategy, model), log_path in LONGCAT_LOGS.items():
        payload.append(
            {
                "dataset": dataset,
                "strategy": strategy,
                "model": model,
                "log_path": log_path,
                "source": "generated_from_existing_log",
            }
        )

    payload.sort(key=lambda item: (item["model"], item["strategy"]))
    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "output": str(OUTPUT_REPORT),
                "count": len(payload),
                "models": sorted({row["model"] for row in payload}),
                "strategies": sorted({row["strategy"] for row in payload}),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()