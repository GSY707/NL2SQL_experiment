"""Plot stacked weighted high-level mechanism distributions for each model and strategy."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from src.scripts.plot_error_distribution_stacked import (
    DEFAULT_REPORT_PATHS,
    build_distribution,
    plot_chart,
    read_jsonl,
    read_report_totals,
)


MECHANISM_ORDER = [
    "reasoning_failure",
    "insufficient_information",
    "sql_construction_or_execution",
    "evaluation_or_annotation_issue",
    "other_or_unclear",
]
MECHANISM_LABELS = {
    "reasoning_failure": "推理失败",
    "insufficient_information": "信息不足",
    "sql_construction_or_execution": "SQL构造/执行问题",
    "evaluation_or_annotation_issue": "评估/标注口径问题",
    "other_or_unclear": "其他/不确定",
}
MECHANISM_COLORS = {
    "reasoning_failure": "#2b79b3",
    "insufficient_information": "#9bb7d9",
    "sql_construction_or_execution": "#d62728",
    "evaluation_or_annotation_issue": "#9467bd",
    "other_or_unclear": "#c5b0d5",
}
MECHANISM_ALIASES = {
    "reasoning failure": "reasoning_failure",
    "reasoning_failure": "reasoning_failure",
    "insufficient information": "insufficient_information",
    "information gap": "insufficient_information",
    "missing information": "insufficient_information",
    "insufficient_information": "insufficient_information",
    "sql construction or execution": "sql_construction_or_execution",
    "sql_construction_or_execution": "sql_construction_or_execution",
    "evaluation or annotation issue": "evaluation_or_annotation_issue",
    "evaluation_or_annotation_issue": "evaluation_or_annotation_issue",
    "other or unclear": "other_or_unclear",
    "other_or_unclear": "other_or_unclear",
}

DEFAULT_INPUT_PATH = (
    "log/reports/reflection_analysis_flash_lite_target_weighted_v2_20260329/"
    "sample_analysis_canonical.jsonl"
)
DEFAULT_OUTPUT_PATH = (
    "log/reports/reflection_analysis_flash_lite_target_weighted_v2_20260329/"
    "mechanism_distribution_stacked.png"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot stacked weighted mechanism distributions by model and strategy")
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
        "--min-group-size",
        type=int,
        default=1,
        help="Skip model-strategy groups with fewer than this many evaluated samples",
    )
    return parser.parse_args()


def normalize_mechanism_label(label: str) -> str:
    normalized = str(label or "").strip().lower().replace("-", "_")
    normalized = "_".join(part for part in normalized.split())
    return MECHANISM_ALIASES.get(normalized) or MECHANISM_ALIASES.get(str(label or "").strip().lower()) or "other_or_unclear"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(message)s")
    args = parse_args()

    rows = read_jsonl(Path(args.input))
    denominator_by_group = read_report_totals(args.reports)
    models, strategies, mechanism_labels, percentage_by_group, error_count_by_group, total_error_rate_by_group = build_distribution(
        rows,
        "mechanism_top_levels",
        args.min_group_size,
        top_k=len(MECHANISM_ORDER),
        denominator_by_group=denominator_by_group,
        transform_label=normalize_mechanism_label,
        ordered_labels=MECHANISM_ORDER,
        default_label="other_or_unclear",
    )

    plot_chart(
        models,
        strategies,
        mechanism_labels,
        percentage_by_group,
        error_count_by_group,
        denominator_by_group,
        total_error_rate_by_group,
        Path(args.output),
        "mechanism_top_levels",
        chart_title="各模型各策略错误率构成（按高层机制分布）",
        subtitle="每个柱子代表一个模型-策略组合；柱内颜色表示高层机制对总测试样本错误率的加权贡献；柱顶显示 错误数/总数 与总错误率",
        legend_title="高层机制",
        colors=MECHANISM_COLORS,
        label_display_map=MECHANISM_LABELS,
    )

    logging.info("Saved chart to %s", args.output)
    logging.info("Models: %s", models)
    logging.info("Strategies: %s", strategies)
    logging.info("Mechanisms: %s", mechanism_labels)


if __name__ == "__main__":
    main()