"""Filter error-prone samples from experiment logs.

Usage:
    python -m src.scripts.filter_error_prone_samples
    python -m src.scripts.filter_error_prone_samples --dataset spider --threshold 0.7
    python -m src.scripts.filter_error_prone_samples --level highly_error_prone

The script scans experiment JSONL logs and a backfill file (containing all
incorrect predictions) to compute per-sample error rates.  It then filters
samples that exceed the requested threshold and emits a JSON file and a
human-readable Markdown report.

Thresholds:
    error_prone          ≥ 50%  (default)
    highly_error_prone   ≥ 70%
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


# ── Defaults ──────────────────────────────────────────────────────────────────

DEFAULT_REPORT_PATHS = [
    "log/reports/e2e_test_report_20260323_040614.json",
    "log/reports/e2e_test_report_20260324_214434.json",
]

DEFAULT_BACKFILL_PATH = "log/experiments/reflection_backfill_full_20260326.jsonl"

PRESET_THRESHOLDS = {
    "error_prone": 0.50,
    "highly_error_prone": 0.70,
}

DEFAULT_OUTPUT_DIR = "log/reports/error_prone_samples"


# ── CLI ───────────────────────────────────────────────────────────────────────

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Filter error-prone samples by error-rate threshold.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Preset levels:\n"
            "  error_prone          error_rate >= 50%%\n"
            "  highly_error_prone   error_rate >= 70%%\n"
        ),
    )
    parser.add_argument(
        "--reports",
        nargs="+",
        default=DEFAULT_REPORT_PATHS,
        help="e2e report JSON files used to locate run logs (default: built-in list)",
    )
    parser.add_argument(
        "--backfill",
        default=DEFAULT_BACKFILL_PATH,
        help="Reflection backfill JSONL with all incorrect-prediction entries",
    )
    parser.add_argument(
        "--dataset",
        default=None,
        help="Filter to a specific dataset (e.g. spider, bird).  Default: all",
    )
    parser.add_argument(
        "--level",
        choices=list(PRESET_THRESHOLDS.keys()),
        default=None,
        help="Preset difficulty level (overrides --threshold)",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Custom error-rate threshold in [0, 1].  Default: 0.50",
    )
    parser.add_argument(
        "--output-dir",
        default=DEFAULT_OUTPUT_DIR,
        help=f"Directory for output files (default: {DEFAULT_OUTPUT_DIR})",
    )
    args = parser.parse_args(argv)

    if args.level:
        args.threshold = PRESET_THRESHOLDS[args.level]
    elif args.threshold is None:
        args.threshold = 0.50
        args.level = "error_prone"

    if not args.level:
        for name, value in PRESET_THRESHOLDS.items():
            if abs(args.threshold - value) < 1e-9:
                args.level = name
                break
        else:
            args.level = f"custom_{int(args.threshold * 100)}pct"

    return args


# ── Data loading ──────────────────────────────────────────────────────────────

def _combo_key(model: Any, strategy: Any, sample_id: Any) -> tuple[str, str, str]:
    return (str(model or ""), str(strategy or ""), str(sample_id or ""))


def load_attempts(
    report_paths: list[str],
    dataset_filter: str | None = None,
) -> tuple[Counter[str], dict[str, str], dict[str, str], dict[str, str]]:
    """Count successful attempts per sample from experiment JSONL logs.

    Returns (attempts_by_sample, question_by_sample, db_by_sample, dataset_by_sample).
    """
    attempts: Counter[str] = Counter()
    questions: dict[str, str] = {}
    dbs: dict[str, str] = {}
    datasets: dict[str, str] = {}
    seen: set[tuple[str, str, str]] = set()

    for report_path_str in report_paths:
        report_path = Path(report_path_str)
        if not report_path.exists():
            print(f"[WARN] Report not found, skipping: {report_path}", file=sys.stderr)
            continue
        report = json.loads(report_path.read_text(encoding="utf-8"))
        for entry in report:
            log_path = Path(entry["log_path"])
            if not log_path.is_absolute():
                log_path = Path.cwd() / log_path
            if not log_path.exists():
                continue

            with log_path.open("r", encoding="utf-8") as fh:
                for raw_line in fh:
                    raw_line = raw_line.strip()
                    if not raw_line:
                        continue
                    row = json.loads(raw_line)

                    if dataset_filter and str(row.get("dataset") or "").lower() != dataset_filter.lower():
                        continue

                    output = row.get("output") or {}
                    predicted_sql = (output.get("predicted_sql") or row.get("predicted_sql") or "").strip()
                    status = output.get("status", row.get("status"))
                    sample_id = str(row.get("sample_id") or "").strip()
                    if not sample_id or not predicted_sql or status != "success":
                        continue

                    run_key = _combo_key(row.get("model"), row.get("strategy"), sample_id)
                    if run_key in seen:
                        continue
                    seen.add(run_key)

                    attempts[sample_id] += 1
                    questions.setdefault(sample_id, str(row.get("question") or ""))
                    dbs.setdefault(sample_id, str(row.get("db_id") or ""))
                    datasets.setdefault(sample_id, str(row.get("dataset") or ""))

    return attempts, questions, dbs, datasets


def load_errors(
    backfill_path: Path,
    dataset_filter: str | None = None,
) -> tuple[Counter[str], dict[str, str], dict[str, str], dict[str, str]]:
    """Count errors per sample from the backfill JSONL (each line = one error)."""
    errors: Counter[str] = Counter()
    questions: dict[str, str] = {}
    dbs: dict[str, str] = {}
    datasets: dict[str, str] = {}

    if not backfill_path.exists():
        print(f"[WARN] Backfill file not found: {backfill_path}", file=sys.stderr)
        return errors, questions, dbs, datasets

    for raw_line in backfill_path.read_text(encoding="utf-8").splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        row = json.loads(raw_line)

        if dataset_filter and str(row.get("dataset") or "").lower() != dataset_filter.lower():
            continue

        sample_id = str(row.get("sample_id") or "").strip()
        if not sample_id:
            continue

        errors[sample_id] += 1
        questions.setdefault(sample_id, str(row.get("question") or ""))
        dbs.setdefault(sample_id, str(row.get("db_id") or ""))
        datasets.setdefault(sample_id, str(row.get("dataset") or ""))

    return errors, questions, dbs, datasets


# ── Core logic ────────────────────────────────────────────────────────────────

def build_ranked_rows(
    attempts_by_sample: Counter[str],
    errors_by_sample: Counter[str],
    questions: dict[str, str],
    dbs: dict[str, str],
    datasets: dict[str, str],
) -> list[dict[str, Any]]:
    """Build a sorted list of dicts with per-sample error statistics."""
    rows: list[dict[str, Any]] = []
    for sample_id, n_attempts in attempts_by_sample.items():
        n_errors = errors_by_sample.get(sample_id, 0)
        rows.append({
            "sample_id": sample_id,
            "dataset": datasets.get(sample_id, ""),
            "db_id": dbs.get(sample_id, ""),
            "question": questions.get(sample_id, ""),
            "attempts": n_attempts,
            "errors": n_errors,
            "error_rate": n_errors / n_attempts if n_attempts else 0.0,
        })
    rows.sort(key=lambda r: (-r["error_rate"], -r["errors"], r["sample_id"]))
    return rows


def filter_by_threshold(rows: list[dict[str, Any]], threshold: float) -> list[dict[str, Any]]:
    return [r for r in rows if r["error_rate"] >= threshold]


# ── Output ────────────────────────────────────────────────────────────────────

def write_json(output_path: Path, filtered: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    payload = {**meta, "samples": filtered}
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_markdown(output_path: Path, filtered: list[dict[str, Any]], meta: dict[str, Any]) -> None:
    level_label = meta["level"]
    threshold_pct = f'{meta["threshold"]:.0%}'

    lines = [
        f"# 易错题集 — {level_label} (错误率 ≥ {threshold_pct})",
        "",
        f"- 生成时间: {meta['generated_at']}",
        f"- 数据集筛选: {meta.get('dataset_filter') or '全部'}",
        f"- 错误率阈值: {threshold_pct}",
        f"- 总样本数（有尝试记录）: {meta['total_samples']}",
        f"- 筛选结果: {len(filtered)} 个易错样本",
        "",
    ]

    # Summary by dataset
    ds_counts: dict[str, int] = defaultdict(int)
    for row in filtered:
        ds_counts[row.get("dataset") or "unknown"] += 1
    if ds_counts:
        lines.append("### 按数据集分布")
        lines.append("")
        lines.append("| 数据集 | 样本数 |")
        lines.append("|--------|-------:|")
        for ds, cnt in sorted(ds_counts.items()):
            lines.append(f"| {ds} | {cnt} |")
        lines.append("")

    # Sample table
    lines.append("### 样本列表")
    lines.append("")
    lines.append("| # | sample_id | dataset | db_id | 错误次数 | 尝试次数 | 错误率 | 问题 |")
    lines.append("|--:|-----------|---------|-------|--------:|--------:|------:|------|")
    for i, row in enumerate(filtered, 1):
        q = row["question"].replace("|", "/").replace("\n", " ")
        if len(q) > 80:
            q = q[:77] + "..."
        lines.append(
            f"| {i} | {row['sample_id']} | {row['dataset']} | {row['db_id']} "
            f"| {row['errors']} | {row['attempts']} | {row['error_rate']:.1%} | {q} |"
        )

    output_path.write_text("\n".join(lines), encoding="utf-8")


# ── Main ──────────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)

    print(f"Loading attempts from {len(args.reports)} report(s)...", file=sys.stderr)
    attempts, q_att, db_att, ds_att = load_attempts(args.reports, args.dataset)

    print(f"Loading errors from {args.backfill}...", file=sys.stderr)
    errors, q_err, db_err, ds_err = load_errors(Path(args.backfill), args.dataset)

    questions = {**q_att, **q_err}
    dbs = {**db_att, **db_err}
    datasets = {**ds_att, **ds_err}

    rows = build_ranked_rows(attempts, errors, questions, dbs, datasets)
    filtered = filter_by_threshold(rows, args.threshold)

    meta = {
        "level": args.level,
        "threshold": args.threshold,
        "dataset_filter": args.dataset,
        "total_samples": len(rows),
        "filtered_count": len(filtered),
        "generated_at": datetime.now().isoformat(timespec="seconds"),
    }

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    suffix = f"_{args.dataset}" if args.dataset else ""
    json_path = output_dir / f"{args.level}{suffix}.json"
    md_path = output_dir / f"{args.level}{suffix}.md"

    write_json(json_path, filtered, meta)
    write_markdown(md_path, filtered, meta)

    # Also emit the two standard preset outputs when running with defaults
    if args.threshold <= 0.50:
        highly = filter_by_threshold(rows, 0.70)
        highly_meta = {**meta, "level": "highly_error_prone", "threshold": 0.70, "filtered_count": len(highly)}
        json_hp = output_dir / f"highly_error_prone{suffix}.json"
        md_hp = output_dir / f"highly_error_prone{suffix}.md"
        write_json(json_hp, highly, highly_meta)
        write_markdown(md_hp, highly, highly_meta)
        print(f"  Highly error-prone (≥70%): {len(highly)} samples → {json_hp}", file=sys.stderr)

    print(f"  Error-prone (≥{args.threshold:.0%}): {len(filtered)} samples → {json_path}", file=sys.stderr)
    print(f"  Markdown report: {md_path}", file=sys.stderr)

    # Compact JSON summary to stdout for scripting
    print(json.dumps({
        "level": args.level,
        "threshold": args.threshold,
        "dataset_filter": args.dataset,
        "total_samples": len(rows),
        "filtered_count": len(filtered),
        "json_path": str(json_path),
        "md_path": str(md_path),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
