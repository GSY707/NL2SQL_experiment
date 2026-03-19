"""
ELO 可视化报告脚本 (Todo 6.3)

生成折线图：
  - 横坐标：模型在公开排行榜上的 ELO 得分（比例间距，反映模型差距）
  - 纵坐标：执行准确率换算后的 ELO 得分
  - 每条线：一种策略，连接该策略在各模型上的得分

用法：
    # 从批量测试 JSON 结果文件生成图表
    python -m src.scripts.visualize_elo --input log/reports/e2e_test_report_xxx.json

    # 使用示例数据（用于演示）
    python -m src.scripts.visualize_elo --demo

    # 指定输出路径
    python -m src.scripts.visualize_elo --input results.json --output log/reports/elo_chart.png
"""

import argparse
import json
import logging
import math
import os
import sys
from datetime import datetime
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # 无显示器环境下使用非交互后端

# 自动检测并配置 CJK 字体（优先 Noto CJK，回退至系统字体）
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
    available = {f.name for f in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return
    # No CJK font found — labels will fall back to English equivalents at render time

_setup_cjk_font()

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

logger = logging.getLogger(__name__)

# ============================================================
# 模型 ELO 配置（来源：LMSYS Chatbot Arena 排行榜）
#
# 如果某个模型的 ELO 未知，请将值设为 None，
# 或直接在下方 MODEL_ELO 字典中填写对应的分数。
#
# 已知分数参考（截至 2026 年初，约数）：
#   https://chat.lmsys.org/ 或 https://lmarena.ai/
# ============================================================
MODEL_ELO: dict[str, Optional[float]] = {
    # ── DeepSeek ──────────────────────────────────────────────
    "deepseek-chat":              1387,   # DeepSeek-V3（官网 0324 版）
    "deepseek-v3.2":              1387,   # 同上（别名）

    # ── OpenAI / VectorEngine ────────────────────────────────
    "gpt-4o-mini":                1273,   # GPT-4o-mini

    # ── Google Gemini ────────────────────────────────────────
    "gemini-2.0-flash":           1354,   # Gemini 2.0 Flash
    "gemini-2.0-flash-lite":      1300,   # Gemini 2.0 Flash-Lite（约数）
    "gemini-2.5-flash-lite":      None,   # ← 请填写 ELO 分数
    "gemini-3.1-flash-lite-preview": None,  # ← 请填写 ELO 分数

    # ── LongCat ──────────────────────────────────────────────
    "LongCat-Flash-Lite":         None,   # ← 请填写 ELO 分数
    "LongCat-Flash-Chat":         None,   # ← 请填写 ELO 分数
    "LongCat-Flash-Thinking":     None,   # ← 请填写 ELO 分数
    "LongCat-Flash-Thinking-2601": None,  # ← 请填写 ELO 分数
}

# ELO 换算基准分（执行准确率 50% 对应的 NL2SQL-ELO）
PERF_ELO_BASE = 1200

# ELO 换算比例因子（标准 ELO 使用 400）
PERF_ELO_SCALE = 400

# 准确率边界截断（避免 log 无穷大）
ACC_CLIP_MIN = 0.001
ACC_CLIP_MAX = 0.999

# 策略展示名称映射
STRATEGY_DISPLAY_NAMES: dict[str, str] = {
    "baseline_direct":       "Direct (Zero-shot)",
    "baseline_fewshot":      "Few-shot",
    "baseline_fewshot_pro":  "Few-shot Pro",
    "self_correction":       "Self-Correction",
    "workflow":              "Workflow",
    "agent_heuristic":       "Agent (Heuristic)",
    "agent_multi_role":      "Multi-Role Agent",
    "framework_vanna":       "Vanna Framework",
}

# 折线颜色循环（每条策略线使用不同颜色）
LINE_COLORS = [
    "#1f77b4",  # 蓝
    "#ff7f0e",  # 橙
    "#2ca02c",  # 绿
    "#d62728",  # 红
    "#9467bd",  # 紫
    "#8c564b",  # 棕
    "#e377c2",  # 粉
    "#7f7f7f",  # 灰
]

LINE_MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


# ============================================================
# ELO 换算
# ============================================================

def accuracy_to_perf_elo(accuracy: float, base: float = PERF_ELO_BASE, scale: float = PERF_ELO_SCALE) -> float:
    """
    将执行准确率换算为 NL2SQL-ELO 得分。

    公式：ELO = base + scale * log10(p / (1 - p))
    含义：把准确率视为"对阵固定基准"的期望胜率，利用 Bradley-Terry 模型反推 ELO。

    Args:
        accuracy: 执行准确率，范围 [0, 1]
        base:     基准 ELO（50% 准确率对应的 ELO）
        scale:    比例因子（标准 ELO 为 400）

    Returns:
        ELO 分数（浮点数）
    """
    p = max(ACC_CLIP_MIN, min(ACC_CLIP_MAX, accuracy))
    return base + scale * math.log10(p / (1.0 - p))


# ============================================================
# 数据加载
# ============================================================

def load_results_from_json(json_path: str) -> list[dict]:
    """从批量测试 JSON 结果文件加载实验结果列表。"""
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    raise ValueError(f"JSON 文件格式不符合预期（应为列表）：{json_path}")


def build_demo_data() -> list[dict]:
    """构造演示数据（用于在无真实结果时展示图表效果）。"""
    demo = [
        # model,                    strategy,               exec_acc
        ("gpt-4o-mini",             "baseline_direct",      0.62),
        ("gpt-4o-mini",             "baseline_fewshot",     0.68),
        ("gpt-4o-mini",             "self_correction",      0.70),
        ("gemini-2.0-flash-lite",   "baseline_direct",      0.65),
        ("gemini-2.0-flash-lite",   "baseline_fewshot",     0.71),
        ("gemini-2.0-flash-lite",   "self_correction",      0.73),
        ("gemini-2.0-flash",        "baseline_direct",      0.72),
        ("gemini-2.0-flash",        "baseline_fewshot",     0.77),
        ("gemini-2.0-flash",        "self_correction",      0.79),
        ("deepseek-chat",           "baseline_direct",      0.75),
        ("deepseek-chat",           "baseline_fewshot",     0.80),
        ("deepseek-chat",           "self_correction",      0.82),
    ]
    results = []
    for model, strategy, acc in demo:
        results.append({
            "model": model,
            "strategy": strategy,
            "execution_accuracy": acc,
            "status": "completed",
        })
    return results


# ============================================================
# 图表生成
# ============================================================

def build_chart_data(
    results: list[dict],
    dataset_filter: Optional[str] = None,
) -> tuple[dict, dict]:
    """
    从实验结果列表构建图表数据。

    Returns:
        (strategy_data, model_elo_map)
        strategy_data:  {strategy_name: [(model_elo_x, perf_elo_y, model_name), ...]}
        model_elo_map:  {model_name: model_elo}
    """
    # 过滤数据集
    filtered = results
    if dataset_filter:
        filtered = [r for r in results if r.get("dataset", "").lower() == dataset_filter.lower()]
        if not filtered:
            # 宽松匹配，允许数据集字段为空时不过滤
            filtered = results

    # 按 (model, strategy) 聚合，计算平均准确率（如有多个数据集）
    acc_map: dict[tuple[str, str], list[float]] = {}
    for r in filtered:
        if r.get("status") in ("error",):
            continue
        acc = r.get("execution_accuracy")
        if acc is None:
            continue
        model = r.get("model", "unknown")
        strategy = r.get("strategy", "unknown")
        key = (model, strategy)
        acc_map.setdefault(key, []).append(float(acc))

    if not acc_map:
        raise ValueError("没有找到有效的实验结果（execution_accuracy 为空或所有实验均失败）。")

    # 查找各模型的 ELO 分数
    unknown_models: list[str] = []
    model_elo_map: dict[str, float] = {}

    all_models = set(m for m, _ in acc_map.keys())
    for model in all_models:
        elo = MODEL_ELO.get(model)
        if elo is None:
            unknown_models.append(model)
        else:
            model_elo_map[model] = elo

    if unknown_models:
        logger.warning(
            "The following models have unknown ELO scores and will be skipped. "
            "Please fill in MODEL_ELO in visualize_elo.py:\n  %s",
            "\n  ".join(unknown_models),
        )
        print(
            f"\n⚠️  The following models have unknown ELO scores and will be skipped:\n"
            + "\n".join(f"  - {m}" for m in unknown_models)
            + "\nPlease fill in their ELO values in src/scripts/visualize_elo.py (MODEL_ELO dict).\n"
        )

    # 按策略分组，构建 (x, y, label) 列表
    strategy_data: dict[str, list[tuple[float, float, str]]] = {}
    for (model, strategy), accs in acc_map.items():
        if model not in model_elo_map:
            continue  # 跳过 ELO 未知的模型
        x = model_elo_map[model]
        y = accuracy_to_perf_elo(sum(accs) / len(accs))
        strategy_data.setdefault(strategy, []).append((x, y, model))

    # 对每条策略线按 x（模型 ELO）升序排列
    for strat in strategy_data:
        strategy_data[strat].sort(key=lambda t: t[0])

    return strategy_data, model_elo_map


def plot_elo_chart(
    strategy_data: dict[str, list[tuple[float, float, str]]],
    model_elo_map: dict[str, float],
    output_path: str,
    dataset_label: str = "",
    title: Optional[str] = None,
) -> None:
    """
    绘制 ELO 折线图并保存。

    Args:
        strategy_data:  {strategy_name: [(model_elo_x, perf_elo_y, model_name), ...]}
        model_elo_map:  {model_name: model_elo}（用于设置 x 轴刻度）
        output_path:    图表保存路径
        dataset_label:  数据集名称（用于标题）
        title:          自定义标题（可选）
    """
    if not strategy_data:
        raise ValueError("没有可绘制的策略数据。")

    fig, ax = plt.subplots(figsize=(13, 7))

    # 收集所有出现在图中的模型及其 ELO
    plotted_models: dict[str, float] = {}
    for points in strategy_data.values():
        for x, _y, model in points:
            plotted_models[model] = x

    # 按 ELO 排序，用于 x 轴刻度
    sorted_models = sorted(plotted_models.items(), key=lambda kv: kv[1])
    x_ticks = [elo for _, elo in sorted_models]
    x_labels = [name for name, _ in sorted_models]

    # 绘制每条策略线
    strategies_sorted = sorted(strategy_data.keys())
    legend_patches = []

    for idx, strategy in enumerate(strategies_sorted):
        points = strategy_data[strategy]
        if not points:
            continue

        color = LINE_COLORS[idx % len(LINE_COLORS)]
        marker = LINE_MARKERS[idx % len(LINE_MARKERS)]
        display_name = STRATEGY_DISPLAY_NAMES.get(strategy, strategy)

        xs = [p[0] for p in points]
        ys = [p[1] for p in points]

        ax.plot(
            xs, ys,
            color=color,
            marker=marker,
            markersize=9,
            linewidth=2,
            linestyle="-",
            zorder=3,
        )

        # 标注各点的准确率
        for x, y, model in points:
            # 将 ELO 反换算回准确率以显示
            acc = 1.0 / (1.0 + 10 ** (-(y - PERF_ELO_BASE) / PERF_ELO_SCALE))
            ax.annotate(
                f"{acc:.1%}",
                xy=(x, y),
                xytext=(4, 6),
                textcoords="offset points",
                fontsize=8,
                color=color,
                zorder=4,
            )

        legend_patches.append(
            mpatches.Patch(color=color, label=display_name)
        )

    # ── X 轴：模型 ELO（比例间距自动体现差距）────────────────
    ax.set_xticks(x_ticks)
    ax.set_xticklabels(x_labels, rotation=18, ha="right", fontsize=10)

    # 添加 ELO 分数标注到刻度下方（使用 x 轴坐标系）
    ax.tick_params(axis="x", which="major", pad=18)

    # ── Y 轴：NL2SQL-ELO ─────────────────────────────────────
    ax.set_ylabel("NL2SQL Performance ELO", fontsize=12)
    ax.set_xlabel("Model Arena ELO  (x-axis spacing reflects ELO gap)", fontsize=12)

    # 添加 Y 轴准确率参考刻度（在 ax 绘图完成后再设置 twinx 范围）
    ref_accuracies = [0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 0.95]
    ref_elos = [accuracy_to_perf_elo(a) for a in ref_accuracies]

    # ── 图表样式 ─────────────────────────────────────────────
    chart_title = title or (
        f"NL2SQL Strategy Performance (ELO)"
        + (f" — {dataset_label.upper()}" if dataset_label else "")
    )
    ax.set_title(chart_title, fontsize=14, fontweight="bold", pad=14)

    ax.legend(
        handles=legend_patches,
        loc="upper left",
        fontsize=10,
        framealpha=0.85,
        title="Strategy",
        title_fontsize=10,
    )

    ax.grid(True, linestyle="--", alpha=0.5, zorder=1)
    ax.set_axisbelow(True)

    # 扩展 x 轴范围，避免边缘数据点被截断
    if x_ticks:
        margin = max(10, (max(x_ticks) - min(x_ticks)) * 0.08) if len(x_ticks) > 1 else 30
        ax.set_xlim(min(x_ticks) - margin, max(x_ticks) + margin)

    # 右侧 Y 轴：准确率参考（在布局确定后设置，避免 ylim 竞争）
    ax2 = ax.twinx()
    ax2.set_ylim(ax.get_ylim())
    ax2.set_yticks(ref_elos)
    ax2.set_yticklabels([f"{a:.0%}" for a in ref_accuracies], fontsize=9)
    ax2.set_ylabel("Execution Accuracy (reference)", fontsize=10)

    fig.tight_layout()

    # 保存
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"✅ Chart saved to: {output_path}")


# ============================================================
# CLI 入口
# ============================================================

def main() -> None:
    parser = argparse.ArgumentParser(
        description="生成 NL2SQL ELO 可视化折线图（Todo 6.3）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--input", "-i",
        metavar="JSON_FILE",
        help="批量测试结果 JSON 文件路径（来自 run_batch_test.py 生成的 .json 报告）",
    )
    parser.add_argument(
        "--output", "-o",
        metavar="PNG_FILE",
        default=None,
        help="图表输出路径（默认：log/reports/elo_chart_<timestamp>.png）",
    )
    parser.add_argument(
        "--dataset", "-d",
        metavar="DATASET",
        default=None,
        help="只使用指定数据集的结果（如 spider、bird、cosql）",
    )
    parser.add_argument(
        "--title",
        metavar="TITLE",
        default=None,
        help="自定义图表标题",
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="使用内置演示数据生成示例图表",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")

    if not args.input and not args.demo:
        parser.print_help()
        print("\nError: please specify --input or use --demo mode.")
        sys.exit(1)

    # 加载数据
    if args.demo:
        results = build_demo_data()
        dataset_label = "demo"
        print("ℹ️  Using demo data to generate chart...")
    else:
        if not os.path.exists(args.input):
            print(f"Error: File not found: {args.input}")
            sys.exit(1)
        results = load_results_from_json(args.input)
        dataset_label = args.dataset or ""
        print(f"ℹ️  Loaded results from: {args.input} ({len(results)} records)")

    # 构建图表数据
    try:
        strategy_data, model_elo_map = build_chart_data(results, dataset_filter=args.dataset)
    except ValueError as e:
        print(f"Error: {e}")
        sys.exit(1)

    if not strategy_data:
        print("Error: All models have unknown ELO scores. Cannot generate chart. Please fill in MODEL_ELO dict.")
        sys.exit(1)

    # 输出路径
    if args.output:
        output_path = args.output
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_path = os.path.join("log", "reports", f"elo_chart_{ts}.png")

    # 生成图表
    plot_elo_chart(
        strategy_data=strategy_data,
        model_elo_map=model_elo_map,
        output_path=output_path,
        dataset_label=dataset_label,
        title=args.title,
    )

    # 打印摘要
    print("\n📊 Chart summary:")
    print(f"  Models (with ELO): {', '.join(sorted(model_elo_map.keys()))}")
    print(f"  Strategies: {', '.join(sorted(strategy_data.keys()))}")
    print(f"  ELO conversion: {PERF_ELO_BASE} + {PERF_ELO_SCALE} * log10(acc / (1-acc))")


if __name__ == "__main__":
    main()
