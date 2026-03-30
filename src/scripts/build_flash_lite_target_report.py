"""Build a focused Spider report for flash-lite models and selected strategies."""

from __future__ import annotations

import json
from pathlib import Path


SOURCE_REPORTS = [
    Path("log/reports/e2e_test_report_20260328_024809.json"),
    Path("log/reports/e2e_test_report_20260328_034918.json"),
    Path("log/reports/e2e_test_report_20260328_042616.json"),
    Path("log/reports/e2e_test_report_20260327_171646.json"),
    Path("log/reports/e2e_test_report_20260328_185707.json"),
]
OUTPUT_REPORT = Path("log/reports/e2e_test_report_flash_lite_target_20260328_complete.json")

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

def _entry_key(row: dict[str, object]) -> tuple[str, str, str]:
    return (
        str(row.get("dataset") or "").strip(),
        str(row.get("strategy") or "").strip(),
        str(row.get("model") or "").strip(),
    )


def _should_replace(existing: dict[str, object] | None, candidate: dict[str, object]) -> bool:
    if existing is None:
        return True

    existing_status = str(existing.get("status") or "")
    candidate_status = str(candidate.get("status") or "")

    if existing_status == "error" and candidate_status != "error":
        return True
    if existing_status != "error" and candidate_status == "error":
        return False

    existing_source = str(existing.get("source_report") or "")
    candidate_source = str(candidate.get("source_report") or "")
    return candidate_source >= existing_source


def main() -> None:
    selected_by_key: dict[tuple[str, str, str], dict[str, object]] = {}

    for source_report in SOURCE_REPORTS:
        if not source_report.exists():
            continue
        source_rows = json.loads(source_report.read_text(encoding="utf-8"))
        for row in source_rows:
            dataset = str(row.get("dataset") or "").strip()
            strategy = str(row.get("strategy") or "").strip()
            model = str(row.get("model") or "").strip()
            if dataset != "spider":
                continue
            if model not in TARGET_MODELS or strategy not in TARGET_STRATEGIES:
                continue

            enriched = dict(row)
            enriched["source_report"] = str(source_report)
            key = _entry_key(enriched)
            if _should_replace(selected_by_key.get(key), enriched):
                selected_by_key[key] = enriched

    payload = list(selected_by_key.values())
    payload.sort(key=lambda item: (str(item["model"]), str(item["strategy"])))
    OUTPUT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_REPORT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print(
        json.dumps(
            {
                "output": str(OUTPUT_REPORT),
                "count": len(payload),
                "models": sorted({row["model"] for row in payload}),
                "strategies": sorted({row["strategy"] for row in payload}),
                "sources": [str(path) for path in SOURCE_REPORTS if path.exists()],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()