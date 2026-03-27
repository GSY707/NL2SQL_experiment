"""Plot ranked sample-level error rates stacked by strategy."""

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

STRATEGY_ORDER = [
    "baseline_direct",
    "baseline_fewshot",
    "baseline_fewshot_pro",
    "workflow",
    "self_correction",
    "agent_heuristic",
    "agent_multi_role",
    "baseline_cot",
]

STRATEGY_LABELS = {
    "baseline_direct": "直接",
    "baseline_fewshot": "少样本",
    "baseline_fewshot_pro": "少样本+",
    "workflow": "工作流",
    "self_correction": "自纠错",
    "agent_heuristic": "Agent",
    "agent_multi_role": "多角色",
    "baseline_cot": "思维链",
}

STRATEGY_COLORS = {
    "baseline_direct": "#2b79b3",
    "baseline_fewshot": "#9bb7d9",
    "baseline_fewshot_pro": "#ff7f0e",
    "workflow": "#ffb870",
    "self_correction": "#2ca02c",
    "agent_heuristic": "#98d784",
    "agent_multi_role": "#d62728",
    "baseline_cot": "#9467bd",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot ranked sample error rates stacked by strategy")
    parser.add_argument("--reports", nargs="+", default=DEFAULT_REPORT_PATHS)
    parser.add_argument("--backfill", default="log/experiments/reflection_backfill_full_20260326.jsonl")
    parser.add_argument(
        "--output",
        default="log/reports/reflection_analysis_full_v2_20260326/sample_error_rate_ranked_by_strategy.png",
    )
    parser.add_argument(
        "--output-json",
        default="log/reports/reflection_analysis_full_v2_20260326/sample_error_rate_ranked_by_strategy.json",
    )
    return parser.parse_args()


def combo_key(model: Any, strategy: Any, sample_id: Any) -> tuple[str, str, str]:
    return (str(model or ""), str(strategy or ""), str(sample_id or ""))


def build_ranked_rows(report_paths: list[str], backfill_path: str) -> list[dict[str, Any]]:
    attempts_by_sample: Counter[str] = Counter()
    errors_by_sample: Counter[str] = Counter()
    strategy_errors_by_sample: dict[str, Counter[str]] = defaultdict(Counter)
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

    for line in Path(backfill_path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        sample_id = str(row.get("sample_id") or "").strip()
        strategy = str(row.get("strategy") or "").strip()
        if sample_id:
            errors_by_sample[sample_id] += 1
            strategy_errors_by_sample[sample_id][strategy] += 1

    rows: list[dict[str, Any]] = []
    for sample_id, attempts in attempts_by_sample.items():
        errors = errors_by_sample.get(sample_id, 0)
        strategy_error_rates = {
            strategy: strategy_errors_by_sample[sample_id].get(strategy, 0) / attempts
            for strategy in STRATEGY_ORDER
            if strategy_errors_by_sample[sample_id].get(strategy, 0) > 0
        }
        rows.append(
            {
                "sample_id": sample_id,
                "attempts": attempts,
                "errors": errors,
                "error_rate": errors / attempts if attempts else 0.0,
                "strategy_error_rates": strategy_error_rates,
            }
        )

    rows.sort(key=lambda item: (-item["error_rate"], -item["errors"], -item["attempts"], item["sample_id"]))
    return rows


def plot_ranked_error_rates(rows: list[dict[str, Any]], output_path: Path) -> None:
    if not rows:
        raise ValueError("No sample rows available for plotting.")

    sample_ids = [row["sample_id"] for row in rows]
    x = np.arange(len(rows))

    fig_width = max(18, len(rows) * 0.16)
    fig, ax = plt.subplots(figsize=(fig_width, 7.5))

    bottoms = np.zeros(len(rows))
    for strategy in STRATEGY_ORDER:
        heights = [row["strategy_error_rates"].get(strategy, 0.0) * 100.0 for row in rows]
        if not any(height > 0 for height in heights):
            continue
        ax.bar(
            x,
            heights,
            width=0.85,
            bottom=bottoms,
            color=STRATEGY_COLORS[strategy],
            edgecolor="white",
            linewidth=0.25,
            label=STRATEGY_LABELS.get(strategy, strategy),
        )
        bottoms += np.array(heights)

    ax.axhline(70, color="#d62728", linestyle="--", linewidth=1.2, label="70% 阈值")
    ax.axhline(50, color="#ff7f0e", linestyle=":", linewidth=1.0, label="50% 阈值")

    ax.set_title("样本错误率排序图（按策略叠加）")
    ax.set_xlabel("样本编号")
    ax.set_ylabel("错误率 (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(-0.8, len(rows) - 0.2)
    ax.set_xticks(x)
    ax.set_xticklabels(sample_ids, rotation=90, fontsize=7)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")

    fig.text(
        0.5,
        0.98,
        "按样本错误率从高到低排序；柱体内部颜色表示不同策略对总错误率的贡献",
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
    rows = build_ranked_rows(args.reports, args.backfill)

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