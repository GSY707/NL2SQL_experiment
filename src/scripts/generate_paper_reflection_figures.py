from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

from src.scripts.plot_error_distribution_stacked import (
    ERROR_FAMILY_COLORS,
    ERROR_FAMILY_ORDER,
    STRATEGY_SHORT_LABELS,
    build_distribution,
)
from src.scripts.plot_sample_error_rates_fresh_common import (
    DIFFICULTY_LABELS,
    STRATEGY_COLORS,
    STRATEGY_LABELS,
    STRATEGY_ORDER,
)


ROOT_DIR = Path(__file__).resolve().parents[2]
REFLECTION_DIR = ROOT_DIR / "report_validation_auto_upgrade" / "reflection_analysis"

plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate paper-ready reflection analysis figures.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT_DIR / "论文" / "论文初稿" / "figures",
        help="Directory used to store generated PNG files.",
    )
    return parser.parse_args()


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def short_model_name(model: str) -> str:
    mapping = {
        "deepseek-chat": "deepseek-chat",
        "gemini-2.0-flash": "gemini-2.0-flash",
        "gemini-2.0-flash-lite": "gemini-2.0-flash-lite",
        "gemini-2.5-flash-lite": "gemini-2.5-flash-lite",
        "gemini-3.1-flash-lite-preview": "gemini-3.1-flash-lite-preview",
    }
    return mapping.get(model, model)


def load_bird_denominators(manifest_path: Path) -> dict[tuple[str, str], int]:
    manifest = load_json(manifest_path)
    denominators: dict[tuple[str, str], int] = {}
    for row in manifest:
        if row.get("dataset") != "bird":
            continue
        model = str(row.get("model") or "").strip()
        strategy = str(row.get("strategy") or "").strip()
        if not model or not strategy:
            continue
        total = int(row.get("known") or row.get("total") or 0)
        if total > 0:
            denominators[(model, strategy)] = total
    return denominators


def draw_bird_family_distribution(output_path: Path) -> None:
    rows = [row for row in load_jsonl(REFLECTION_DIR / "error_analysis_records.jsonl") if row.get("dataset") == "bird"]
    denominators = load_bird_denominators(REFLECTION_DIR / "analysis_manifest.json")
    models, strategies, labels, percentages, _error_counts, totals = build_distribution(
        rows=rows,
        field_name="error_family_weights",
        min_group_size=1,
        top_k=10,
        denominator_by_group=denominators,
        transform_label=None,
        ordered_labels=ERROR_FAMILY_ORDER,
        default_label="其他",
    )

    group_gap = 1.55
    bar_width = 0.64
    bars_per_group = len(strategies)
    group_span = bars_per_group + group_gap
    model_centers = np.arange(len(models)) * group_span
    offsets = np.arange(bars_per_group) - (bars_per_group - 1) / 2

    fig, ax = plt.subplots(figsize=(11.8, 4.8), dpi=220)
    all_bar_positions: list[float] = []
    all_bar_labels: list[str] = []

    for strategy_index, strategy in enumerate(strategies):
        positions = model_centers + offsets[strategy_index]
        bottoms = np.zeros(len(models))
        all_bar_positions.extend(positions.tolist())
        all_bar_labels.extend([STRATEGY_SHORT_LABELS.get(strategy, strategy) for _ in models])

        for label in labels:
            heights = [percentages.get((model, strategy), {}).get(label, 0.0) for model in models]
            if not any(value > 0 for value in heights):
                continue
            ax.bar(
                positions,
                heights,
                width=bar_width,
                bottom=bottoms,
                color=ERROR_FAMILY_COLORS.get(label, "#999999"),
                edgecolor="white",
                linewidth=0.35,
            )
            bottoms += np.array(heights)

        for model_index, model in enumerate(models):
            value = totals.get((model, strategy), 0.0)
            if value > 0:
                ax.text(
                    positions[model_index],
                    value + 1.5,
                    f"{value:.0f}%",
                    ha="center",
                    va="bottom",
                    fontsize=6.6,
                    color="#4A4A4A",
                )

    for index, center in enumerate(model_centers):
        left = center + offsets[0] - bar_width / 2 - 0.22
        right = center + offsets[-1] + bar_width / 2 + 0.22
        ax.axvspan(left, right, color="#000000", alpha=0.025 if index % 2 == 0 else 0.0)

    ax.set_ylim(0, 100)
    ax.set_ylabel("错误率 (%)")
    ax.set_xlabel("模型 / 策略")
    ax.set_title("BIRD 错误大类分布（正文压缩版）", pad=10)
    ax.set_xticks(model_centers)
    ax.set_xticklabels([short_model_name(model) for model in models], fontsize=9.2)
    ax.tick_params(axis="x", which="major", pad=22)
    ax.set_xticks(all_bar_positions, minor=True)
    ax.set_xticklabels(all_bar_labels, minor=True, rotation=90, fontsize=7.2)
    ax.tick_params(axis="x", which="minor", pad=2, length=0)
    ax.set_yticks(np.arange(0, 101, 10))
    ax.grid(axis="y", linestyle="--", alpha=0.25)
    ax.set_axisbelow(True)

    legend_handles = [Patch(facecolor=ERROR_FAMILY_COLORS[label], edgecolor="none", label=label) for label in labels if label in ERROR_FAMILY_COLORS]
    ax.legend(
        handles=legend_handles,
        ncol=min(5, len(legend_handles)),
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.20),
        fontsize=8.2,
    )

    fig.text(
        0.5,
        0.01,
        "按模型分组、按策略排列；保留颜色构成与总体错误率，压缩横向尺度以适配正文版心。",
        ha="center",
        va="bottom",
        fontsize=8.4,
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
            ax.axvline(index - 0.5, color="#BBBBBB", linestyle="--", linewidth=0.8)
            center = (start + index - 1) / 2
            ax.text(center, ymax + 2.8, f"{DIFFICULTY_LABELS.get(current, current)}\n(n={index - start})", ha="center", va="bottom", fontsize=7.2)
            start = index
            current = difficulty
    center = (start + len(rows) - 1) / 2
    ax.text(center, ymax + 2.8, f"{DIFFICULTY_LABELS.get(current, current)}\n(n={len(rows) - start})", ha="center", va="bottom", fontsize=7.2)


def draw_bird_strategy_strip(output_path: Path) -> None:
    rows = load_json(REFLECTION_DIR / "sample_error_rate_ranked_by_strategy_bird.json")
    x = np.arange(len(rows))
    strategy_order = [strategy for strategy in STRATEGY_ORDER if any(strategy in row.get("stack_error_rates", {}) for row in rows)]

    fig, ax = plt.subplots(figsize=(11.8, 3.1), dpi=220)
    bottoms = np.zeros(len(rows))
    for strategy in strategy_order:
        heights = [row.get("stack_error_rates", {}).get(strategy, 0.0) * 100.0 for row in rows]
        if not any(value > 0 for value in heights):
            continue
        ax.bar(
            x,
            heights,
            width=0.98,
            bottom=bottoms,
            color=STRATEGY_COLORS.get(strategy, "#999999"),
            edgecolor="none",
            linewidth=0.0,
        )
        bottoms += np.array(heights)

    add_difficulty_sections(ax, rows, 100)
    ax.axhline(70, color="#D92D20", linestyle="--", linewidth=1.0)
    ax.axhline(50, color="#F79009", linestyle=":", linewidth=0.9)
    ax.set_ylim(0, 108)
    ax.set_xlim(-0.5, len(rows) - 0.5)
    ax.set_ylabel("错误率 (%)")
    ax.set_title("BIRD 样本级错误色带图（按策略）", pad=10)
    ax.set_xticks([])
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.grid(axis="y", linestyle="--", alpha=0.22)
    ax.set_axisbelow(True)

    legend_handles = [
        Patch(facecolor=STRATEGY_COLORS.get(strategy, "#999999"), edgecolor="none", label=STRATEGY_LABELS.get(strategy, strategy))
        for strategy in strategy_order
    ]
    ax.legend(
        handles=legend_handles,
        ncol=min(4, len(legend_handles)),
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.22),
        fontsize=8.2,
    )

    fig.text(
        0.5,
        0.01,
        "横轴按错误样本排序并省略样本名称，仅保留颜色分布、难度分段与错误率阈值。",
        ha="center",
        va="bottom",
        fontsize=8.4,
        color="#555555",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.03, 0.08, 0.995, 0.92))
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    draw_bird_family_distribution(args.output_dir / "reflection_bird_error_family_compact.png")
    draw_bird_strategy_strip(args.output_dir / "reflection_bird_strategy_strip_compact.png")
    print(f"Generated paper reflection figures in {args.output_dir}")


if __name__ == "__main__":
    main()