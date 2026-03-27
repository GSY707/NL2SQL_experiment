"""Plot stacked error-distribution bars for each model and strategy."""

from __future__ import annotations

import argparse
import json
import logging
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


logger = logging.getLogger(__name__)

DEFAULT_STRATEGY_ORDER = [
    "baseline_direct",
    "baseline_fewshot",
    "baseline_fewshot_pro",
    "workflow",
    "self_correction",
    "agent_heuristic",
    "agent_multi_role",
    "baseline_cot",
]

STRATEGY_SHORT_LABELS = {
    "baseline_direct": "直接",
    "baseline_fewshot": "少样本",
    "baseline_fewshot_pro": "少样本+",
    "workflow": "工作流",
    "self_correction": "自纠错",
    "agent_heuristic": "Agent",
    "agent_multi_role": "多角色",
    "baseline_cot": "思维链",
}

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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot stacked error distributions by model and strategy")
    parser.add_argument(
        "--input",
        default="log/reports/reflection_analysis_full_v2_20260326/sample_analysis_canonical.jsonl",
        help="Input sample_analysis_canonical.jsonl path",
    )
    parser.add_argument(
        "--output",
        default="log/reports/reflection_analysis_full_v2_20260326/error_distribution_stacked.png",
        help="Output image path",
    )
    parser.add_argument(
        "--reports",
        nargs="+",
        default=DEFAULT_REPORT_PATHS,
        help="Historical e2e report JSON files used to recover each model-strategy total sample count",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=10,
        help="Keep top-K error types in legend; merge the rest into Other",
    )
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=1,
        help="Skip model-strategy groups with fewer than this many rows",
    )
    parser.add_argument(
        "--field",
        choices=["canonical_primary_failure_modes", "canonical_secondary_failure_modes"],
        default="canonical_primary_failure_modes",
        help="Which canonical error field to use for the stacked distribution",
    )
    parser.add_argument(
        "--use-chinese-families",
        action="store_true",
        default=True,
        help="Aggregate raw error labels into broader Chinese error families",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def read_report_totals(paths: list[str]) -> dict[tuple[str, str], int]:
    totals: Counter[tuple[str, str]] = Counter()
    for path_str in paths:
        path = Path(path_str)
        if not path.exists():
            logger.warning("Report path not found: %s", path)
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for item in payload:
            extra = (item.get("by_difficulty") or {}).get("extra") or {}
            model = str(item.get("model") or "").strip()
            strategy = str(item.get("strategy") or "").strip()
            if not model or not strategy:
                continue
            totals[(model, strategy)] += int(extra.get("evaluated", 0) or 0)
    return dict(totals)


def select_error_label(row: dict[str, Any], field_name: str) -> str:
    labels = row.get(field_name) or []
    if isinstance(labels, list):
        for label in labels:
            text = str(label).strip()
            if text:
                return text

    status = str(row.get("analysis_status") or "").strip()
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

    if normalized in {"missing reflection explanation", "analysis llm error", "uncategorized"}:
        return "其他"

    return "其他"


def order_strategies(strategies: set[str]) -> list[str]:
    ordered = [strategy for strategy in DEFAULT_STRATEGY_ORDER if strategy in strategies]
    ordered.extend(sorted(strategy for strategy in strategies if strategy not in set(ordered)))
    return ordered


def build_distribution(
    rows: list[dict[str, Any]],
    field_name: str,
    min_group_size: int,
    top_k: int,
    denominator_by_group: dict[tuple[str, str], int],
    use_chinese_families: bool,
) -> tuple[list[str], list[str], list[str], dict[tuple[str, str], dict[str, float]], dict[tuple[str, str], int], dict[tuple[str, str], float]]:
    grouped_counts: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    error_count_by_group: dict[tuple[str, str], int] = Counter()
    global_error_counts: Counter[str] = Counter()

    for row in rows:
        model = str(row.get("model") or "").strip()
        strategy = str(row.get("strategy") or "").strip()
        if not model or not strategy:
            continue

        error_label = select_error_label(row, field_name)
        if use_chinese_families:
            error_label = map_error_to_family(error_label)
        group_key = (model, strategy)
        grouped_counts[group_key][error_label] += 1
        error_count_by_group[group_key] += 1
        global_error_counts[error_label] += 1

    valid_groups = {
        key for key, total in denominator_by_group.items()
        if total >= min_group_size and key in grouped_counts
    }
    models = sorted({model for model, _strategy in valid_groups})
    strategies = order_strategies({strategy for _model, strategy in valid_groups})

    if use_chinese_families:
        error_types = [label for label in ERROR_FAMILY_ORDER if label in global_error_counts]
    else:
        top_error_types = [label for label, _count in global_error_counts.most_common(max(1, top_k))]
        has_other = any(label not in top_error_types for label in global_error_counts)
        error_types = list(top_error_types)
        if has_other:
            error_types.append("其他")

    percentage_by_group: dict[tuple[str, str], dict[str, float]] = {}
    total_error_rate_by_group: dict[tuple[str, str], float] = {}
    for group_key in valid_groups:
        total = denominator_by_group[group_key]
        wrong = error_count_by_group[group_key]
        total_error_rate_by_group[group_key] = wrong / total * 100.0 if total else 0.0
        percentages = {error_type: 0.0 for error_type in error_types}
        other_count = 0
        for label, count in grouped_counts[group_key].items():
            if use_chinese_families:
                percentages[label] = count / total * 100.0
            elif label in top_error_types:
                percentages[label] = count / total * 100.0
            else:
                other_count += count
        if "其他" in percentages:
            percentages["其他"] = other_count / total * 100.0
        percentage_by_group[group_key] = percentages

    return models, strategies, error_types, percentage_by_group, dict(error_count_by_group), total_error_rate_by_group


def make_color_map(labels: list[str]) -> dict[str, tuple[float, float, float, float]]:
    cmap = plt.get_cmap("tab20")
    return {label: cmap(index % cmap.N) for index, label in enumerate(labels)}


def plot_chart(
    models: list[str],
    strategies: list[str],
    error_types: list[str],
    percentage_by_group: dict[tuple[str, str], dict[str, float]],
    error_count_by_group: dict[tuple[str, str], int],
    denominator_by_group: dict[tuple[str, str], int],
    total_error_rate_by_group: dict[tuple[str, str], float],
    output_path: Path,
    field_name: str,
) -> None:
    bars_per_group = len(strategies)
    if not models or not strategies:
        raise ValueError("No valid model/strategy groups found in input data.")

    group_gap = 1.8
    bar_width = 0.75
    group_span = bars_per_group + group_gap
    model_centers = np.arange(len(models)) * group_span
    offsets = np.arange(bars_per_group) - (bars_per_group - 1) / 2

    fig_width = max(14, len(models) * max(3.2, bars_per_group * 0.9))
    fig, ax = plt.subplots(figsize=(fig_width, 8.5))
    colors = make_color_map(error_types)

    all_bar_positions: list[float] = []
    all_bar_labels: list[str] = []

    for strategy_index, strategy in enumerate(strategies):
        positions = model_centers + offsets[strategy_index]
        bottoms = np.zeros(len(models))

        all_bar_positions.extend(positions.tolist())
        all_bar_labels.extend([STRATEGY_SHORT_LABELS.get(strategy, strategy) for _ in models])

        for error_type in error_types:
            heights = [
                percentage_by_group.get((model, strategy), {}).get(error_type, 0.0)
                for model in models
            ]
            ax.bar(
                positions,
                heights,
                width=bar_width,
                bottom=bottoms,
                color=colors[error_type],
                edgecolor="white",
                linewidth=0.4,
                label=error_type if strategy_index == 0 else None,
            )
            bottoms += np.array(heights)

    for index, center in enumerate(model_centers):
        left = center + offsets[0] - bar_width / 2 - 0.25
        right = center + offsets[-1] + bar_width / 2 + 0.25
        ax.axvspan(left, right, color="#000000", alpha=0.025 if index % 2 == 0 else 0.0)
        if index < len(model_centers) - 1:
            ax.axvline((right + (model_centers[index + 1] + offsets[0] - bar_width / 2 - 0.25)) / 2, color="#CCCCCC", linestyle="--", linewidth=0.8)

    annotate_totals(
        ax,
        models,
        strategies,
        model_centers,
        offsets,
        error_count_by_group,
        denominator_by_group,
        total_error_rate_by_group,
    )

    max_rate = max(total_error_rate_by_group.values(), default=0.0)
    ax.set_ylim(0, max(55, np.ceil(max_rate / 5.0) * 5 + 6))
    ax.set_ylabel("错误率 (%)")
    ax.set_title("各模型各策略错误率构成（叠加柱状图）")
    ax.set_xticks(model_centers)
    ax.set_xticklabels(models, fontsize=11)
    ax.tick_params(axis="x", which="major", pad=28)
    ax.set_xlabel("模型")

    ax.set_xticks(all_bar_positions, minor=True)
    ax.set_xticklabels(all_bar_labels, minor=True, rotation=90, fontsize=9)
    ax.tick_params(axis="x", which="minor", pad=2, length=0)

    ax.set_yticks(np.arange(0, int(ax.get_ylim()[1]) + 1, 5))
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    subtitle = "每个柱子代表一个模型-策略组合；柱内颜色表示各错误大类对总测试样本错误率的贡献；柱顶显示 错误数/总数 与总错误率"
    fig.text(0.5, 0.965, subtitle, ha="center", va="top", fontsize=10, color="#444444")
    fig.text(0.012, 0.015, f"错误字段: {field_name}", fontsize=9, color="#555555")

    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(
        unique.values(),
        unique.keys(),
        title="错误类型",
        bbox_to_anchor=(1.02, 1.0),
        loc="upper left",
        frameon=False,
    )

    fig.tight_layout(rect=(0.02, 0.06, 0.82, 0.93))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def annotate_totals(
    ax: Any,
    models: list[str],
    strategies: list[str],
    model_centers: np.ndarray,
    offsets: np.ndarray,
    error_count_by_group: dict[tuple[str, str], int],
    denominator_by_group: dict[tuple[str, str], int],
    total_error_rate_by_group: dict[tuple[str, str], float],
) -> None:
    for strategy_index, strategy in enumerate(strategies):
        positions = model_centers + offsets[strategy_index]
        for model_index, model in enumerate(models):
            key = (model, strategy)
            total = denominator_by_group.get(key, 0)
            wrong = error_count_by_group.get(key, 0)
            error_rate = total_error_rate_by_group.get(key, 0.0)
            if total <= 0:
                continue
            ax.text(
                positions[model_index],
                error_rate + 0.8,
                f"{wrong}/{total}\n{error_rate:.1f}%",
                ha="center",
                va="bottom",
                fontsize=7.8,
                rotation=90,
                color="#444444",
            )


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    rows = read_jsonl(input_path)
    denominator_by_group = read_report_totals(args.reports)
    models, strategies, error_types, percentage_by_group, error_count_by_group, total_error_rate_by_group = build_distribution(
        rows,
        args.field,
        args.min_group_size,
        args.top_k,
        denominator_by_group,
        args.use_chinese_families,
    )
    plot_chart(
        models,
        strategies,
        error_types,
        percentage_by_group,
        error_count_by_group,
        denominator_by_group,
        total_error_rate_by_group,
        output_path,
        args.field,
    )

    logger.info("Saved chart to %s", output_path)
    logger.info("Models: %s", models)
    logger.info("Strategies: %s", strategies)
    logger.info("Error types: %s", error_types)


if __name__ == "__main__":
    main()