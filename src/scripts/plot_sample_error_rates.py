"""Plot ranked sample-level error rates across historical model-strategy runs."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")


def _setup_cjk_font() -> None:
    import matplotlib.font_manager as fm

    candidates = [
        "Noto Sans CJK SC",
        "Noto Sans CJK TC",
        "WenQuanYi Micro Hei",
        "AR PL UMing CN",
        "SimHei",
        "Microsoft YaHei",
    ]
    available = {font.name for font in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return


_setup_cjk_font()

import matplotlib.pyplot as plt
import numpy as np


DEFAULT_REPORT_PATHS = [
    "log/reports/e2e_test_report_20260323_040614.json",
    "log/reports/e2e_test_report_20260324_214434.json",
]

ERROR_FAMILY_ORDER = [
    "连接",
    "过滤",
    "列引用",
    "逻辑",
    "分组",
    "聚合",
    "去重/集合",
    "结构",
    "评估/数据",
    "其他",
]

ERROR_FAMILY_COLORS = {
    "连接": "#2b79b3",
    "过滤": "#9bb7d9",
    "列引用": "#ff7f0e",
    "逻辑": "#ffb870",
    "分组": "#2ca02c",
    "聚合": "#98d784",
    "去重/集合": "#d62728",
    "结构": "#ff9896",
    "评估/数据": "#9467bd",
    "其他": "#c5b0d5",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot ranked sample error rates")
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
        "--analysis-input",
        default="log/reports/reflection_analysis_full_v2_20260326/sample_analysis_canonical.jsonl",
        help="Sample-level canonical analysis JSONL used to recover error families per run",
    )
    parser.add_argument(
        "--output",
        default="log/reports/reflection_analysis_full_v2_20260326/sample_error_rate_ranked.png",
        help="Output image path",
    )
    parser.add_argument(
        "--output-json",
        default="log/reports/reflection_analysis_full_v2_20260326/sample_error_rate_ranked.json",
        help="Output JSON path for the full ranked sample list",
    )
    return parser.parse_args()


def combo_key(model: Any, strategy: Any, sample_id: Any) -> tuple[str, str, str]:
    return (str(model or ""), str(strategy or ""), str(sample_id or ""))


def select_error_label(row: dict[str, Any]) -> str:
    labels = row.get("canonical_primary_failure_modes") or []
    if isinstance(labels, list):
        for label in labels:
            text = str(label).strip()
            if text:
                return text

    status = str(row.get("analysis_status") or row.get("status") or "").strip()
    if status == "missing_reflection_explanation":
        return "Missing Reflection Explanation"
    if status == "llm_error":
        return "Analysis LLM Error"
    return "Uncategorized"


def map_error_to_family(label: str) -> str:
    normalized = (label or "").strip().lower().replace("_", " ")
    compact = normalized.replace("-", " ")

    if any(token in compact for token in ["evaluation", "gold", "dataset", "data issue", "criteria"]):
        return "评估/数据"
    if any(token in compact for token in ["except", "intersect", "union", "distinct", "duplicate", "dedup", "inclusion", "exclusion"]):
        return "去重/集合"
    if any(token in compact for token in ["join", "alias", "table reference", "table join", "bridge table", "source table", "missing table", "table alias"]):
        return "连接"
    if any(token in compact for token in ["filter", "condition", "where", "boundary", "case sensitivity", "casing", "literal", "match", "official language", "state representation", "trim"]):
        return "过滤"
    if any(token in compact for token in ["column", "projection", "select field", "select columns", "missing column", "wrong column", "column order", "projected entity", "projection shape"]):
        return "列引用"
    if any(token in compact for token in ["group by", "grouping", "grouped by"]):
        return "分组"
    if any(token in compact for token in ["aggregation", "aggregate", "count", "sum", "avg", "min", "max", "youngest", "most popular"]):
        return "聚合"
    if any(token in compact for token in ["syntax", "sql structure", "structure", "incomplete sql", "clause", "casting", "order by", "subquery", "having"]):
        return "结构"
    if any(token in compact for token in ["logic", "misinterpret", "complexity", "confusion", "wrong approach", "query logic"]):
        return "逻辑"
    return "其他"


def build_ranked_rows(report_paths: list[str], backfill_path: str, analysis_input_path: str) -> list[dict[str, Any]]:
    attempts_by_sample: Counter[str] = Counter()
    errors_by_sample: Counter[str] = Counter()
    family_errors_by_sample: dict[str, Counter[str]] = defaultdict(Counter)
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

    family_by_run: dict[tuple[str, str, str], str] = {}
    for line in Path(analysis_input_path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        run_key = combo_key(row.get("model"), row.get("strategy"), row.get("sample_id"))
        family_by_run[run_key] = map_error_to_family(select_error_label(row))

    for line in Path(backfill_path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        sample_id = str(row.get("sample_id") or "").strip()
        if sample_id:
            errors_by_sample[sample_id] += 1
            run_key = combo_key(row.get("model"), row.get("strategy"), sample_id)
            family = family_by_run.get(run_key, "其他")
            family_errors_by_sample[sample_id][family] += 1

    rows: list[dict[str, Any]] = []
    for sample_id, attempts in attempts_by_sample.items():
        errors = errors_by_sample.get(sample_id, 0)
        family_error_rates = {
            family: family_errors_by_sample[sample_id].get(family, 0) / attempts
            for family in ERROR_FAMILY_ORDER
            if family_errors_by_sample[sample_id].get(family, 0) > 0
        }
        rows.append(
            {
                "sample_id": sample_id,
                "attempts": attempts,
                "errors": errors,
                "error_rate": errors / attempts if attempts else 0.0,
                "family_error_rates": family_error_rates,
            }
        )

    rows.sort(key=lambda item: (-item["error_rate"], -item["errors"], -item["attempts"], item["sample_id"]))
    return rows


def plot_ranked_error_rates(rows: list[dict[str, Any]], output_path: Path) -> None:
    if not rows:
        raise ValueError("No sample rows available for plotting.")

    sample_ids = [row["sample_id"] for row in rows]
    error_rates = [row["error_rate"] * 100.0 for row in rows]
    x = np.arange(len(rows))

    fig_width = max(18, len(rows) * 0.16)
    fig, ax = plt.subplots(figsize=(fig_width, 7.5))

    bottoms = np.zeros(len(rows))
    for family in ERROR_FAMILY_ORDER:
        heights = [row["family_error_rates"].get(family, 0.0) * 100.0 for row in rows]
        if not any(height > 0 for height in heights):
            continue
        ax.bar(
            x,
            heights,
            width=0.85,
            bottom=bottoms,
            color=ERROR_FAMILY_COLORS[family],
            edgecolor="white",
            linewidth=0.25,
            label=family,
        )
        bottoms += np.array(heights)

    ax.axhline(70, color="#d62728", linestyle="--", linewidth=1.2, label="70% 阈值")
    ax.axhline(50, color="#ff7f0e", linestyle=":", linewidth=1.0, label="50% 阈值")

    ax.set_title("样本错误率排序图（按错误类型叠加）")
    ax.set_xlabel("样本编号")
    ax.set_ylabel("错误率 (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.8, len(rows) - 0.2)
    ax.set_xticks(x)
    ax.set_xticklabels(sample_ids, rotation=90, fontsize=7)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", ncol=1)

    fig.text(
        0.5,
        0.98,
        "按样本错误率从高到低排序；左侧样本更难，柱体内部颜色表示错误类型对总错误率的贡献",
        ha="center",
        va="top",
        fontsize=10,
        color="#444444",
    )

    fig.tight_layout(rect=(0.02, 0.08, 0.995, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    rows = build_ranked_rows(args.reports, args.backfill, args.analysis_input)

    output_json_path = Path(args.output_json)
    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    output_json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    plot_ranked_error_rates(rows, Path(args.output))

    print(
        json.dumps(
            {
                "output": args.output,
                "output_json": args.output_json,
                "sample_count": len(rows),
                "top5": rows[:5],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()