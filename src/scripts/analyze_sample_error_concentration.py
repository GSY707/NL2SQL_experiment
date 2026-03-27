"""Analyze sample-level error concentration across historical model-strategy runs."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_REPORT_PATHS = [
    "log/reports/e2e_test_report_20260323_040614.json",
    "log/reports/e2e_test_report_20260324_214434.json",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze hardest samples by error probability")
    parser.add_argument(
        "--reports",
        nargs="+",
        default=DEFAULT_REPORT_PATHS,
        help="Historical e2e report JSON files used to locate run logs",
    )
    parser.add_argument(
        "--backfill",
        default="log/experiments/reflection_backfill_full_20260326.jsonl",
        help="Reflection backfill JSONL containing all wrong sample runs",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=30,
        help="Number of top hardest samples to emit",
    )
    parser.add_argument(
        "--output-dir",
        default="log/reports/reflection_analysis_full_v2_20260326",
        help="Directory for markdown/json outputs",
    )
    return parser.parse_args()


def combo_key(model: Any, strategy: Any, sample_id: Any) -> tuple[str, str, str]:
    return (str(model or ""), str(strategy or ""), str(sample_id or ""))


def load_attempts(report_paths: list[str]) -> tuple[Counter[str], dict[str, str], dict[str, str]]:
    attempts_by_sample: Counter[str] = Counter()
    question_by_sample: dict[str, str] = {}
    db_by_sample: dict[str, str] = {}
    seen_runs: set[tuple[str, str, str]] = set()

    for report_path_str in report_paths:
        report_path = Path(report_path_str)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        for entry in report:
            log_path = Path(entry["log_path"])
            if not log_path.is_absolute():
                log_path = Path.cwd() / log_path
            if not log_path.exists():
                continue

            with log_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    output = row.get("output") or {}
                    predicted_sql = (output.get("predicted_sql") or row.get("predicted_sql") or "").strip()
                    status = output.get("status", row.get("status"))
                    sample_id = str(row.get("sample_id") or "").strip()
                    if not sample_id or not predicted_sql or status != "success":
                        continue

                    run_key = combo_key(row.get("model"), row.get("strategy"), sample_id)
                    if run_key in seen_runs:
                        continue
                    seen_runs.add(run_key)

                    attempts_by_sample[sample_id] += 1
                    question_by_sample.setdefault(sample_id, str(row.get("question") or ""))
                    db_by_sample.setdefault(sample_id, str(row.get("db_id") or ""))

    return attempts_by_sample, question_by_sample, db_by_sample


def load_errors(backfill_path: Path) -> tuple[Counter[str], dict[str, str], dict[str, str]]:
    errors_by_sample: Counter[str] = Counter()
    question_by_sample: dict[str, str] = {}
    db_by_sample: dict[str, str] = {}

    for line in backfill_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        sample_id = str(row.get("sample_id") or "").strip()
        if not sample_id:
            continue
        errors_by_sample[sample_id] += 1
        question_by_sample.setdefault(sample_id, str(row.get("question") or ""))
        db_by_sample.setdefault(sample_id, str(row.get("db_id") or ""))

    return errors_by_sample, question_by_sample, db_by_sample


def build_rows(
    attempts_by_sample: Counter[str],
    errors_by_sample: Counter[str],
    question_by_sample: dict[str, str],
    db_by_sample: dict[str, str],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for sample_id, attempts in attempts_by_sample.items():
        errors = errors_by_sample.get(sample_id, 0)
        rows.append(
            {
                "sample_id": sample_id,
                "db_id": db_by_sample.get(sample_id, ""),
                "question": question_by_sample.get(sample_id, ""),
                "attempts": attempts,
                "errors": errors,
                "error_rate": errors / attempts if attempts else 0.0,
            }
        )
    rows.sort(key=lambda item: (-item["error_rate"], -item["errors"], -item["attempts"], item["sample_id"]))
    return rows


def summarize(rows: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    any_error = [row for row in rows if row["errors"] > 0]
    total_error_runs = sum(row["errors"] for row in rows)
    top10_error_share = sum(row["errors"] for row in rows[:10]) / total_error_runs if total_error_runs else 0.0
    topk_error_share = sum(row["errors"] for row in rows[:top_k]) / total_error_runs if total_error_runs else 0.0
    always_wrong = sum(1 for row in rows if row["attempts"] > 0 and row["errors"] == row["attempts"])
    ge_80 = sum(1 for row in rows if row["attempts"] > 0 and row["error_rate"] >= 0.8)
    ge_50 = sum(1 for row in rows if row["attempts"] > 0 and row["error_rate"] >= 0.5)

    return {
        "distinct_samples_attempted": len(rows),
        "samples_with_any_error": len(any_error),
        "total_error_runs": total_error_runs,
        "top10_error_share": top10_error_share,
        "topk_error_share": topk_error_share,
        "always_wrong_samples": always_wrong,
        "samples_error_rate_ge_80pct": ge_80,
        "samples_error_rate_ge_50pct": ge_50,
    }


def write_outputs(output_dir: Path, summary: dict[str, Any], rows: list[dict[str, Any]], top_k: int) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    md_path = output_dir / "sample_error_top30.md"
    json_path = output_dir / "sample_error_top30.json"

    payload = {**summary, "top_samples": rows[:top_k]}
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# 样本级错误率 Top30",
        "",
        "- 统计口径：分母是样本在所有历史模型-策略运行中成功产出 SQL 并被纳入评测的次数；分子是其中出错的次数。",
        f"- 覆盖样本数：{summary['distinct_samples_attempted']}",
        f"- 至少错过一次的样本数：{summary['samples_with_any_error']}",
        f"- 总错误运行数：{summary['total_error_runs']}",
        f"- Top10 样本占全部错误运行的比例：{summary['top10_error_share']:.2%}",
        f"- Top{top_k} 样本占全部错误运行的比例：{summary['topk_error_share']:.2%}",
        f"- 100% 出错样本数：{summary['always_wrong_samples']}",
        f"- 错误率 >= 80% 的样本数：{summary['samples_error_rate_ge_80pct']}",
        f"- 错误率 >= 50% 的样本数：{summary['samples_error_rate_ge_50pct']}",
        "",
        "| 排名 | sample_id | db_id | 错误次数 | 尝试次数 | 错误率 | 问题 |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for index, row in enumerate(rows[:top_k], start=1):
        question = row["question"].replace("|", "/").replace("\n", " ")
        lines.append(
            f"| {index} | {row['sample_id']} | {row['db_id']} | {row['errors']} | {row['attempts']} | {row['error_rate']:.1%} | {question} |"
        )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path, json_path


def main() -> None:
    args = parse_args()
    attempts_by_sample, question_from_attempts, db_from_attempts = load_attempts(args.reports)
    errors_by_sample, question_from_errors, db_from_errors = load_errors(Path(args.backfill))

    question_by_sample = {**question_from_attempts, **question_from_errors}
    db_by_sample = {**db_from_attempts, **db_from_errors}
    rows = build_rows(attempts_by_sample, errors_by_sample, question_by_sample, db_by_sample)
    summary = summarize(rows, args.top_k)
    md_path, json_path = write_outputs(Path(args.output_dir), summary, rows, args.top_k)

    print(
        json.dumps(
            {
                "summary": summary,
                "top5": rows[:5],
                "markdown_path": str(md_path),
                "json_path": str(json_path),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()