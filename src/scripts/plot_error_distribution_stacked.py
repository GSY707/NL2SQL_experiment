"""Plot stacked weighted error distributions for each model and strategy."""

from __future__ import annotations

import argparse
import json
import logging
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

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
    "baseline_cot",
    "self_correction",
    "workflow",
    "agent_heuristic",
    "agent_multi_role",
    "framework_vanna",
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
    "framework_vanna": "Vanna",
}

DEFAULT_REPORT_PATHS = [
    "log/reports/e2e_test_report_flash_lite_target_20260328_complete.json",
]
DEFAULT_INPUT_PATH = (
    "log/reports/reflection_analysis_flash_lite_target_weighted_v2_20260329/"
    "sample_analysis_canonical.jsonl"
)
DEFAULT_OUTPUT_PATH = (
    "log/reports/reflection_analysis_flash_lite_target_weighted_v2_20260329/"
    "error_distribution_stacked_weighted.png"
)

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
WEIGHTED_FIELD_NAMES = {
    "weighted_failure_modes",
    "canonical_weighted_failure_modes",
    "error_family_weights",
    "mechanism_top_levels",
    "mechanism_subcategories",
    "canonical_mechanism_subcategories",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot stacked weighted error distributions by model and strategy")
    parser.add_argument(
        "--input",
        default=DEFAULT_INPUT_PATH,
        help="Input sample_analysis_canonical.jsonl path",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_PATH,
        help="Output image path",
    )
    parser.add_argument(
        "--reports",
        nargs="+",
        default=DEFAULT_REPORT_PATHS,
        help="Report JSON files used to recover each model-strategy evaluated sample count",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=12,
        help="Keep top-K error labels in legend when not aggregating into Chinese families",
    )
    parser.add_argument(
        "--min-group-size",
        type=int,
        default=1,
        help="Skip model-strategy groups with fewer than this many evaluated samples",
    )
    parser.add_argument(
        "--field",
        choices=[
            "canonical_primary_failure_modes",
            "canonical_secondary_failure_modes",
            "canonical_weighted_failure_modes",
            "error_family_weights",
        ],
        default="canonical_weighted_failure_modes",
        help="Which error field to use for the stacked distribution",
    )
    parser.add_argument(
        "--use-chinese-families",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Aggregate weighted error labels into broader Chinese error families",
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
    totals: dict[tuple[str, str], int] = {}
    for path_str in paths:
        path = Path(path_str)
        if not path.exists():
            logger.warning("Report path not found: %s", path)
            continue
        payload = json.loads(path.read_text(encoding="utf-8"))
        for item in payload:
            model = str(item.get("model") or "").strip()
            strategy = str(item.get("strategy") or "").strip()
            if not model or not strategy:
                continue

            evaluated_total = sum(
                int((stats or {}).get("evaluated", 0) or 0)
                for stats in (item.get("by_difficulty") or {}).values()
            )
            if evaluated_total <= 0:
                evaluated_total = int(item.get("completed", 0) or 0)
            if evaluated_total <= 0:
                evaluated_total = int(item.get("total", 0) or 0)

            group_key = (model, strategy)
            totals[group_key] = max(totals.get(group_key, 0), evaluated_total)
    return totals


def fallback_label_for_row(row: dict[str, Any], default_label: str) -> str:
    status = str(row.get("analysis_status") or "").strip()
    if status == "missing_reflection_explanation":
        return "Missing Reflection Explanation"
    if status == "llm_error":
        return "Analysis LLM Error"
    return default_label


def iter_row_contributions(
    row: dict[str, Any],
    field_name: str,
    default_label: str,
) -> list[tuple[str, float]]:
    values = row.get(field_name) or []

    if field_name in WEIGHTED_FIELD_NAMES:
        contributions: list[tuple[str, float]] = []
        total_weight = 0.0
        if isinstance(values, list):
            for item in values:
                if not isinstance(item, dict):
                    continue
                label = str(item.get("label") or "").strip()
                if not label:
                    continue
                try:
                    weight = float(item.get("weight", 0.0))
                except (TypeError, ValueError):
                    weight = 0.0
                if weight <= 0:
                    continue
                contributions.append((label, weight))
                total_weight += weight
        if contributions and total_weight > 0:
            return [(label, weight / total_weight) for label, weight in contributions]
        return [(fallback_label_for_row(row, default_label), 1.0)]

    if isinstance(values, list):
        for label in values:
            text = str(label).strip()
            if text:
                return [(text, 1.0)]
    return [(fallback_label_for_row(row, default_label), 1.0)]


def map_error_to_family(label: str) -> str:
    normalized = (label or "").strip().lower().replace("_", " ")
    compact = normalized.replace("-", " ")

    if any(
        token in compact
        for token in [
            "evaluation",
            "annotation",
            "gold",
            "equivalent",
            "equivalence",
            "mismatch",
            "data issue",
            "dataset issue",
            "no failure",
        ]
    ):
        return "评估/数据"

    if any(token in compact for token in ["except", "intersect", "union", "distinct", "dedup", "set operation"]):
        return "去重/集合"

    if any(token in compact for token in ["join", "foreign key", "relation path", "bridge table", "table path"]):
        return "连接"

    if any(
        token in compact
        for token in [
            "filter",
            "literal",
            "pattern matching",
            "like",
            "predicate",
            "condition",
            "operator",
            "extremum",
            "normalization",
            "trailing space",
        ]
    ):
        return "过滤"

    if any(
        token in compact
        for token in [
            "column",
            "output",
            "attribute",
            "projection",
            "select field",
            "select columns",
            "output element",
        ]
    ):
        return "列引用"

    if any(token in compact for token in ["group by", "grouping", "missing grouping", "wrong grouping"]):
        return "分组"

    if any(token in compact for token in ["aggregation", "aggregate", "count", "sum", "avg", "min", "max"]):
        return "聚合"

    if any(
        token in compact
        for token in [
            "syntax",
            "malformed sql",
            "sql construction",
            "construction",
            "execution only",
            "formatting",
            "order by",
            "having",
            "subquery",
            "clause",
            "cast",
        ]
    ):
        return "结构"

    if any(token in compact for token in ["reasoning", "logic", "interpret", "misread", "misunderstand"]):
        return "逻辑"

    if compact in {"missing reflection explanation", "analysis llm error", "uncategorized"}:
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
    transform_label: Callable[[str], str] | None = None,
    ordered_labels: list[str] | None = None,
    default_label: str = "其他",
) -> tuple[list[str], list[str], list[str], dict[tuple[str, str], dict[str, float]], dict[tuple[str, str], int], dict[tuple[str, str], float]]:
    grouped_weights: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    error_count_by_group: Counter[tuple[str, str]] = Counter()
    global_label_weights: Counter[str] = Counter()

    for row in rows:
        model = str(row.get("model") or "").strip()
        strategy = str(row.get("strategy") or "").strip()
        if not model or not strategy:
            continue

        group_key = (model, strategy)
        error_count_by_group[group_key] += 1
        for raw_label, weight in iter_row_contributions(row, field_name, default_label):
            label = transform_label(raw_label) if transform_label else raw_label
            label = label or default_label
            grouped_weights[group_key][label] += weight
            global_label_weights[label] += weight

    valid_groups = {
        key for key, total in denominator_by_group.items() if total >= min_group_size and key in error_count_by_group
    }
    models = sorted({model for model, _strategy in valid_groups})
    strategies = order_strategies({strategy for _model, strategy in valid_groups})

    if ordered_labels is not None:
        label_order = [label for label in ordered_labels if label in global_label_weights]
        label_order.extend(sorted(label for label in global_label_weights if label not in set(label_order)))
    else:
        top_labels = [label for label, _weight in global_label_weights.most_common(max(1, top_k))]
        has_other = any(label not in top_labels for label in global_label_weights)
        label_order = list(top_labels)
        if has_other and default_label not in label_order:
            label_order.append(default_label)

    percentage_by_group: dict[tuple[str, str], dict[str, float]] = {}
    total_error_rate_by_group: dict[tuple[str, str], float] = {}
    label_order_set = set(label_order)
    for group_key in valid_groups:
        total = denominator_by_group[group_key]
        wrong = error_count_by_group[group_key]
        total_error_rate_by_group[group_key] = wrong / total * 100.0 if total else 0.0
        percentages = {label: 0.0 for label in label_order}
        other_weight = 0.0
        for label, weight in grouped_weights[group_key].items():
            if ordered_labels is not None or label in label_order_set:
                if label not in percentages:
                    percentages[label] = 0.0
                percentages[label] += weight / total * 100.0 if total else 0.0
            else:
                other_weight += weight
        if default_label in percentages and other_weight > 0:
            percentages[default_label] += other_weight / total * 100.0 if total else 0.0
        percentage_by_group[group_key] = percentages

    return models, strategies, label_order, percentage_by_group, dict(error_count_by_group), total_error_rate_by_group


def make_color_map(
    labels: list[str],
    explicit_colors: dict[str, str] | None = None,
) -> dict[str, Any]:
    cmap = plt.get_cmap("tab20")
    color_map: dict[str, Any] = {}
    for index, label in enumerate(labels):
        if explicit_colors and label in explicit_colors:
            color_map[label] = explicit_colors[label]
        else:
            color_map[label] = cmap(index % cmap.N)
    return color_map


def plot_chart(
    models: list[str],
    strategies: list[str],
    stack_labels: list[str],
    percentage_by_group: dict[tuple[str, str], dict[str, float]],
    error_count_by_group: dict[tuple[str, str], int],
    denominator_by_group: dict[tuple[str, str], int],
    total_error_rate_by_group: dict[tuple[str, str], float],
    output_path: Path,
    field_name: str,
    chart_title: str,
    subtitle: str,
    legend_title: str,
    colors: dict[str, str] | None = None,
    label_display_map: dict[str, str] | None = None,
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
    color_map = make_color_map(stack_labels, colors)

    all_bar_positions: list[float] = []
    all_bar_labels: list[str] = []

    for strategy_index, strategy in enumerate(strategies):
        positions = model_centers + offsets[strategy_index]
        bottoms = np.zeros(len(models))

        all_bar_positions.extend(positions.tolist())
        all_bar_labels.extend([STRATEGY_SHORT_LABELS.get(strategy, strategy) for _ in models])

        for stack_label in stack_labels:
            heights = [
                percentage_by_group.get((model, strategy), {}).get(stack_label, 0.0)
                for model in models
            ]
            ax.bar(
                positions,
                heights,
                width=bar_width,
                bottom=bottoms,
                color=color_map[stack_label],
                edgecolor="white",
                linewidth=0.4,
                label=(label_display_map or {}).get(stack_label, stack_label) if strategy_index == 0 else None,
            )
            bottoms += np.array(heights)

    for index, center in enumerate(model_centers):
        left = center + offsets[0] - bar_width / 2 - 0.25
        right = center + offsets[-1] + bar_width / 2 + 0.25
        ax.axvspan(left, right, color="#000000", alpha=0.025 if index % 2 == 0 else 0.0)
        if index < len(model_centers) - 1:
            next_left = model_centers[index + 1] + offsets[0] - bar_width / 2 - 0.25
            ax.axvline((right + next_left) / 2, color="#CCCCCC", linestyle="--", linewidth=0.8)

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
    ax.set_title(chart_title)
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

    fig.text(0.5, 0.965, subtitle, ha="center", va="top", fontsize=10, color="#444444")
    fig.text(0.012, 0.015, f"错误字段: {field_name}", fontsize=9, color="#555555")

    handles, labels = ax.get_legend_handles_labels()
    unique = dict(zip(labels, handles))
    ax.legend(
        unique.values(),
        unique.keys(),
        title=legend_title,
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
    transform_label = map_error_to_family if args.use_chinese_families else None
    ordered_labels = ERROR_FAMILY_ORDER if args.use_chinese_families else None
    default_label = "其他"

    models, strategies, error_types, percentage_by_group, error_count_by_group, total_error_rate_by_group = build_distribution(
        rows,
        args.field,
        args.min_group_size,
        args.top_k,
        denominator_by_group,
        transform_label=transform_label,
        ordered_labels=ordered_labels,
        default_label=default_label,
    )

    if args.field in {"canonical_weighted_failure_modes", "error_family_weights"}:
        chart_title = "各模型各策略错误率构成（按加权错误原因）"
        subtitle = "每个柱子代表一个模型-策略组合；柱内颜色表示各错误大类对总测试样本错误率的加权贡献；柱顶显示 错误数/总数 与总错误率"
    elif args.field == "canonical_secondary_failure_modes":
        chart_title = "各模型各策略错误率构成（按次错误原因）"
        subtitle = "每个柱子代表一个模型-策略组合；柱内颜色表示次错误原因对总测试样本错误率的贡献；柱顶显示 错误数/总数 与总错误率"
    else:
        chart_title = "各模型各策略错误率构成（按主错误原因）"
        subtitle = "每个柱子代表一个模型-策略组合；柱内颜色表示主错误原因对总测试样本错误率的贡献；柱顶显示 错误数/总数 与总错误率"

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
        chart_title=chart_title,
        subtitle=subtitle,
        legend_title="错误类型",
        colors=ERROR_FAMILY_COLORS if args.use_chinese_families else None,
    )

    logger.info("Saved chart to %s", output_path)
    logger.info("Models: %s", models)
    logger.info("Strategies: %s", strategies)
    logger.info("Error types: %s", error_types)


if __name__ == "__main__":
    main()