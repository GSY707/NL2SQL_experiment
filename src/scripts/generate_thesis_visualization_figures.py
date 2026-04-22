from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

ROOT_DIR = Path(__file__).resolve().parents[2]
FIGURE_DIR = ROOT_DIR / "论文" / "论文初稿" / "figures"
REFLECTION_DIR = ROOT_DIR / "report_validation_auto_upgrade" / "reflection_analysis"
LATEST_RECORDS = ROOT_DIR / "report" / "latest_sample_records.jsonl"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

ERROR_FAMILY_ORDER = ["连接", "过滤", "列引用", "逻辑", "分组", "聚合", "去重/集合", "结构", "评估/数据", "其他"]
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
    "sql_construction_or_execution": "SQL 构造/执行问题",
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

STRATEGY_ORDER = [
    "baseline_direct",
    "workflow",
    "agent_heuristic",
    "baseline_fewshot_pro",
    "baseline_fewshot",
    "self_correction",
    "framework_vanna",
    "agent_multi_role",
]
STRATEGY_LABELS = {
    "baseline_direct": "Direct",
    "baseline_fewshot": "Few-shot",
    "baseline_fewshot_pro": "Few-shot Pro",
    "self_correction": "Self-Correction",
    "workflow": "Workflow",
    "agent_heuristic": "Agent Heuristic",
    "agent_multi_role": "Multi-Role Agent",
    "framework_vanna": "Vanna RAG",
}
STRATEGY_COLORS = {
    "baseline_direct": "#155eef",
    "baseline_fewshot": "#06aed5",
    "baseline_fewshot_pro": "#7c3aed",
    "self_correction": "#dc6803",
    "workflow": "#039855",
    "agent_heuristic": "#c4320a",
    "agent_multi_role": "#7a271a",
    "framework_vanna": "#344054",
}

MODEL_ELO = {
    "LongCat-Flash-Lite": 1300,
    "gemini-2.0-flash-lite": 1329,
    "gemini-2.5-flash-lite": 1368,
    "gemini-3.1-flash-lite-preview": 1426,
    "deepseek-chat": 1424,
    "deepseek-v3.2": 1424,
    "gemini-3-flash-preview": 1475,
    "gemini-3.1-pro-preview": 1493,
}
MODEL_TICK_LABELS = {
    1300: "LongCat\n1300",
    1329: "G2.0 FL\n1329",
    1368: "G2.5 FL\n1368",
    1426: "G3.1 FL\n1426",
    1475: "G3 Flash\n1475",
    1493: "G3.1 Pro\n1493",
}
MAIN_STRATEGIES = {"baseline_direct", "workflow", "agent_heuristic"}
MIN_PLOT_SAMPLE_COUNT = 100

DIFFICULTY_LABELS = {
    "extra": "Extra",
    "hard": "Hard",
    "medium": "Medium",
    "easy": "Easy",
    "unknown": "Unknown",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate thesis-ready visualization figures.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=FIGURE_DIR,
        help="Directory used to store generated thesis figures.",
    )
    return parser.parse_args()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl_rows(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def is_correct_record(record: dict) -> bool:
    if record.get("execution_match") is not None or record.get("exact_match") is not None:
        return bool(record.get("execution_match") or record.get("exact_match"))
    evaluation = record.get("evaluation") or {}
    return bool(evaluation.get("execution_match") or evaluation.get("exact_match"))


def spider_extra_accuracy_rows() -> dict[str, list[dict[str, float | int | str]]]:
    records = load_jsonl_rows(LATEST_RECORDS)
    grouped: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for record in records:
        if record.get("dataset") != "spider" or record.get("difficulty") != "extra":
            continue
        strategy = record.get("strategy")
        model = record.get("model")
        if not strategy or not model:
            continue
        grouped[(strategy, model)].append(record)

    series: dict[str, list[dict[str, float | int | str]]] = {}
    for strategy in STRATEGY_ORDER:
        points = []
        for (point_strategy, model), point_rows in grouped.items():
            if point_strategy != strategy:
                continue
            elo = MODEL_ELO.get(model)
            if elo is None or len(point_rows) < MIN_PLOT_SAMPLE_COUNT:
                continue
            accuracy = sum(is_correct_record(row) for row in point_rows) / len(point_rows) * 100.0
            points.append(
                {
                    "model": model,
                    "elo": elo,
                    "accuracy": accuracy,
                    "samples": len(point_rows),
                }
            )
        if points:
            series[strategy] = sorted(points, key=lambda item: item["elo"])
    return series


def draw_spider_extra_accuracy_elo_chart(output_path: Path) -> None:
    series = spider_extra_accuracy_rows()
    fig, ax = plt.subplots(figsize=(11.6, 6.2), dpi=220)

    for strategy in STRATEGY_ORDER:
        points = series.get(strategy)
        if not points:
            continue

        x_values = [point["elo"] for point in points]
        y_values = [point["accuracy"] for point in points]
        is_main_strategy = strategy in MAIN_STRATEGIES

        line_style = "-" if is_main_strategy else "--"
        alpha = 0.96 if is_main_strategy else 0.72
        line_width = 2.7 if is_main_strategy else 1.8
        marker_size = 5.8 if is_main_strategy else 4.6

        ax.plot(
            x_values,
            y_values,
            linestyle=line_style,
            marker="o",
            markersize=marker_size,
            linewidth=line_width,
            alpha=alpha,
            color=STRATEGY_COLORS.get(strategy, "#666666"),
            label=STRATEGY_LABELS.get(strategy, strategy),
            zorder=4 if is_main_strategy else 2,
        )

        if is_main_strategy:
            highlight_elos = {points[0]["elo"], points[-1]["elo"]}
            if strategy == "agent_heuristic":
                highlight_elos.add(1426)
            for point in points:
                if point["elo"] not in highlight_elos:
                    continue
                ax.text(
                    point["elo"],
                    point["accuracy"] + 0.9,
                    f"{point['accuracy']:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    color=STRATEGY_COLORS.get(strategy, "#666666"),
                )

    direct_last = series["baseline_direct"][-1]
    agent_last = series["agent_heuristic"][-1]
    ax.annotate(
        "强模型段仍由 Direct 领跑",
        xy=(direct_last["elo"], direct_last["accuracy"]),
        xytext=(1452, 72.4),
        arrowprops={"arrowstyle": "->", "linewidth": 1.0, "color": "#555555"},
        fontsize=8.2,
        color="#444444",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#fffdf7", "ec": "#d8d1c4"},
        zorder=10,
    )
    ax.annotate(
        "Agent 有提升，\n但没有稳定反超",
        xy=(agent_last["elo"], agent_last["accuracy"]),
        xytext=(1460, 63.1),
        arrowprops={"arrowstyle": "->", "linewidth": 1.0, "color": "#555555"},
        fontsize=8.0,
        color="#444444",
        bbox={"boxstyle": "round,pad=0.25", "fc": "#fffdf7", "ec": "#d8d1c4"},
        zorder=10,
    )

    ax.text(
        1338,
        69.9,
        "Few-shot Pro 仅作上限参考",
        fontsize=8.0,
        color="#5b3cc4",
    )

    tick_values = sorted({point["elo"] for points in series.values() for point in points})
    ax.set_xticks(tick_values)
    ax.set_xticklabels(
        [MODEL_TICK_LABELS.get(value, str(value)) for value in tick_values],
        fontsize=7.6,
        rotation=18,
        ha="right",
    )
    ax.tick_params(axis="x", pad=6)
    ax.set_ylabel("执行准确率 (%)")
    ax.set_xlabel("模型 Arena ELO（近似代表模型能力）")
    ax.set_ylim(36, 74)
    ax.set_xlim(min(tick_values) - 26, max(tick_values) + 22)
    ax.set_title("Spider Extra 上不同策略的准确率-ELO 折线图", fontsize=13.2, pad=10)
    ax.grid(axis="y", linestyle="--", alpha=0.24)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, ncol=2, loc="lower right", fontsize=8.2)

    fig.text(
        0.5,
        0.01,
        "仅展示 Spider Extra 中样本数不少于 100 的策略-模型组合。三类主力策略额外覆盖 LongCat 与两档更强模型，补充策略主要集中在 Flash-Lite 三代。",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#555555",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.03, 0.08, 0.995, 0.95))
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def add_difficulty_sections(ax, rows: list[dict], ymax: float) -> None:
    if not rows:
        return
    start = 0
    current = rows[0].get("difficulty", "unknown")
    for index, row in enumerate(rows[1:], start=1):
        difficulty = row.get("difficulty", "unknown")
        if difficulty != current:
            ax.axvline(index - 0.5, color="#BDBDBD", linestyle="--", linewidth=0.8)
            center = (start + index - 1) / 2
            ax.text(center, ymax + 2.2, f"{DIFFICULTY_LABELS.get(current, current)}\n(n={index - start})", ha="center", va="bottom", fontsize=7.0)
            start = index
            current = difficulty
    center = (start + len(rows) - 1) / 2
    ax.text(center, ymax + 2.2, f"{DIFFICULTY_LABELS.get(current, current)}\n(n={len(rows) - start})", ha="center", va="bottom", fontsize=7.0)


def draw_spider_mechanism_strip(output_path: Path) -> None:
    rows = load_json(REFLECTION_DIR / "sample_error_rate_ranked_by_mechanism_spider.json")
    x = np.arange(len(rows))
    bottoms = np.zeros(len(rows))

    fig, ax = plt.subplots(figsize=(10.8, 3.4), dpi=220)
    for mechanism in MECHANISM_ORDER:
        heights = [row.get("stack_error_rates", {}).get(mechanism, 0.0) * 100.0 for row in rows]
        if not any(value > 0 for value in heights):
            continue
        ax.bar(
            x,
            heights,
            width=0.98,
            bottom=bottoms,
            color=MECHANISM_COLORS.get(mechanism, "#999999"),
            edgecolor="none",
        )
        bottoms += np.array(heights)

    add_difficulty_sections(ax, rows, 100)
    ax.axhline(70, color="#D92D20", linestyle="--", linewidth=0.9)
    ax.axhline(50, color="#F79009", linestyle=":", linewidth=0.9)
    ax.set_ylim(0, 107)
    ax.set_xlim(-0.5, len(rows) - 0.5)
    ax.set_ylabel("错误率 (%)")
    ax.set_title("Spider 样本错误率色带图：按高层机制堆叠", fontsize=12.8, pad=10)
    ax.set_xticks([])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y", linestyle="--", alpha=0.22)
    ax.set_axisbelow(True)

    handles = [Patch(facecolor=MECHANISM_COLORS[key], edgecolor="none", label=MECHANISM_LABELS[key]) for key in MECHANISM_ORDER]
    ax.legend(handles=handles, ncol=3, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=8.1)

    fig.text(
        0.5,
        0.01,
        "横轴按样本错误率从高到低排序，并按难度分段；图内仅保留机制构成与错误率阈值，不再显示样本编号。",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#555555",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.03, 0.07, 0.995, 0.92))
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def draw_spider_family_strip(output_path: Path) -> None:
    rows = load_json(REFLECTION_DIR / "sample_error_rate_ranked_spider.json")
    x = np.arange(len(rows))
    bottoms = np.zeros(len(rows))

    fig, ax = plt.subplots(figsize=(10.8, 3.6), dpi=220)
    for family in ERROR_FAMILY_ORDER:
        heights = [row.get("stack_error_rates", {}).get(family, 0.0) * 100.0 for row in rows]
        if not any(value > 0 for value in heights):
            continue
        ax.bar(
            x,
            heights,
            width=0.98,
            bottom=bottoms,
            color=ERROR_FAMILY_COLORS.get(family, "#999999"),
            edgecolor="none",
        )
        bottoms += np.array(heights)

    add_difficulty_sections(ax, rows, 100)
    ax.axhline(70, color="#D92D20", linestyle="--", linewidth=0.9)
    ax.axhline(50, color="#F79009", linestyle=":", linewidth=0.9)
    ax.set_ylim(0, 107)
    ax.set_xlim(-0.5, len(rows) - 0.5)
    ax.set_ylabel("错误率 (%)")
    ax.set_title("Spider 样本错误率色带图：按错误大类堆叠", fontsize=12.8, pad=10)
    ax.set_xticks([])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y", linestyle="--", alpha=0.22)
    ax.set_axisbelow(True)

    handles = [Patch(facecolor=ERROR_FAMILY_COLORS[key], edgecolor="none", label=key) for key in ERROR_FAMILY_ORDER]
    ax.legend(handles=handles, ncol=5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.24), fontsize=7.8)

    fig.text(
        0.5,
        0.01,
        "颜色表示错误家族构成。随着样本从易到难移动，逻辑与结构错误在右侧高错误区间明显增多。",
        ha="center",
        va="bottom",
        fontsize=8.3,
        color="#555555",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.03, 0.09, 0.995, 0.92))
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir
    draw_spider_extra_accuracy_elo_chart(output_dir / "spider_extra_accuracy_elo_cn.png")
    draw_spider_mechanism_strip(output_dir / "sample_error_rate_ranked_by_mechanism_spider_cn.png")
    draw_spider_family_strip(output_dir / "sample_error_rate_ranked_spider_cn.png")
    print(f"Generated thesis visualization figures in {output_dir}")


if __name__ == "__main__":
    main()
