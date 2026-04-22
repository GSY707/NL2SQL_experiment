"""验证猜想: Agent模式是否随模型能力提升而获益最大?

核心猜想: Agent模式的准确率增长斜率最陡，将在强模型时代超越其他策略。
早期证据: Spider extra难度, 3个gemini-fl模型, Agent增长最快。
本分析: 用全量数据(33K+记录)全面验证或证伪。

输出到: report/charts/hypothesis_validation/

图表:
  H1: 复现早期图 + 扩展至全量数据 -- 准确率 vs 模型ELO (Spider extra)
  H2: 增长斜率对比 (按难度分面, 按策略着色)
  H3: 跨数据集验证 -- Agent vs Direct增益是否随模型能力增大
  H4: Agent相对优势热力图 (难度×模型)
  H5: 小样本 vs 全量对比 -- 为什么早期结论偏差
  H6: CoSQL特殊现象 -- Agent在对话场景的优势
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
from scipy import stats as sp_stats

# ── CJK font ─────────────────────────────────────────────────────────
def _setup_cjk_font() -> None:
    import matplotlib.font_manager as fm
    for name in ["SimHei", "Microsoft YaHei", "Noto Sans CJK SC"]:
        if name in {f.name for f in fm.fontManager.ttflist}:
            matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return

_setup_cjk_font()

PROJECT = Path(__file__).resolve().parents[2]
LATEST_RECORDS = PROJECT / "report" / "latest_sample_records.jsonl"
OUTPUT_DIR = PROJECT / "report" / "charts" / "hypothesis_validation"

# 模型Arena ELO(用于X轴排序, 代表模型能力)
MODEL_ELO = {
    "LongCat-Flash-Lite": 1300,
    "gemini-2.0-flash-lite": 1329,
    "gemini-2.5-flash-lite": 1368,
    "gemini-3.1-flash-lite-preview": 1426,
    "deepseek-chat": 1424,
    "gemini-3-flash-preview": 1475,
    "gemini-3.1-pro-preview": 1493,
}

# 只用确定的能力排序链 (Gemini flash-lite系列 + pro系列)
GEMINI_FL_CHAIN = ["gemini-2.0-flash-lite", "gemini-2.5-flash-lite", "gemini-3.1-flash-lite-preview"]
EXTENDED_CHAIN = GEMINI_FL_CHAIN + ["gemini-3-flash-preview", "gemini-3.1-pro-preview"]

STRATEGY_COLORS = {
    "baseline_direct": "#1f77b4", "workflow": "#ff7f0e",
    "agent_heuristic": "#2ca02c", "baseline_fewshot_pro": "#d62728",
    "agent_multi_role": "#9467bd", "baseline_fewshot": "#8c564b",
    "self_correction": "#e377c2", "framework_vanna": "#7f7f7f",
}
STRATEGY_LABELS = {
    "baseline_direct": "Direct", "workflow": "Workflow",
    "agent_heuristic": "Agent", "baseline_fewshot_pro": "Few-shot Pro",
    "agent_multi_role": "Multi-Role", "baseline_fewshot": "Few-shot",
    "self_correction": "Self-Correction", "framework_vanna": "Vanna",
}
MAIN_STRATEGIES = ["baseline_direct", "workflow", "agent_heuristic"]

DIFFICULTY_ORDER = {
    "spider": ["easy", "medium", "hard", "extra"],
    "bird": ["easy", "medium", "hard"],
}


def sl(s: str) -> str:
    return STRATEGY_LABELS.get(s, s)


def load_records() -> list[dict]:
    rows = []
    for line in LATEST_RECORDS.read_text("utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def is_correct(r: dict) -> bool:
    return bool(r.get("execution_match") or r.get("exact_match"))


def compute_accuracy(recs: list[dict]) -> float | None:
    if not recs:
        return None
    return sum(is_correct(r) for r in recs) / len(recs) * 100


def wilson_ci(n_correct: int, n_total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for binomial proportion (as percentage)."""
    if n_total == 0:
        return (0, 0)
    p = n_correct / n_total
    denom = 1 + z**2 / n_total
    center = (p + z**2 / (2 * n_total)) / denom
    margin = z * ((p * (1 - p) / n_total + z**2 / (4 * n_total**2)) ** 0.5) / denom
    return (max(0, center - margin) * 100, min(1, center + margin) * 100)


# ── H1: 复现+扩展早期ELO图 (Spider extra) ────────────────────────────
def plot_h1_elo_growth_spider_extra(all_recs: list[dict]) -> Path:
    """核心图: X=模型能力(Arena ELO), Y=准确率, 每条线=一个策略。
    同时标注早期数据(虚线)和当前全量数据(实线)。"""
    ds_extra = [r for r in all_recs if r["dataset"] == "spider" and r.get("difficulty") == "extra"]

    # 早期报告数据 (直接硬编码, 来自e2e_test_report_20260323)
    early_data = {
        "baseline_direct": {"gemini-2.0-flash-lite": 57.06, "gemini-2.5-flash-lite": 55.28, "gemini-3.1-flash-lite-preview": 60.98},
        "workflow": {"gemini-2.0-flash-lite": 58.28, "gemini-2.5-flash-lite": 62.81, "gemini-3.1-flash-lite-preview": 68.31},
        "agent_heuristic": {"gemini-2.0-flash-lite": 52.47, "gemini-2.5-flash-lite": 58.02, "gemini-3.1-flash-lite-preview": 67.47},
        "baseline_fewshot_pro": {"gemini-2.0-flash-lite": 68.07, "gemini-2.5-flash-lite": 68.71, "gemini-3.1-flash-lite-preview": 66.06},
    }

    # Current data
    strats_present = sorted(set(r["strategy"] for r in ds_extra))
    models_present = sorted(set(r["strategy"] for r in ds_extra))  # fix below

    fig, ax = plt.subplots(figsize=(14, 8))

    # Plot ALL strategies from current data
    all_strats = ["baseline_direct", "workflow", "agent_heuristic", "baseline_fewshot_pro",
                  "agent_multi_role", "baseline_fewshot", "self_correction", "framework_vanna"]

    for st in all_strats:
        st_recs = [r for r in ds_extra if r["strategy"] == st]
        if not st_recs:
            continue
        models_in_st = sorted(set(r["model"] for r in st_recs))

        # 按ELO排序并绘制
        elo_acc = []
        for m in models_in_st:
            if m not in MODEL_ELO:
                continue
            m_recs = [r for r in st_recs if r["model"] == m]
            acc = compute_accuracy(m_recs)
            if acc is not None:
                elo_acc.append((MODEL_ELO[m], acc, len(m_recs), m))

        elo_acc.sort(key=lambda x: x[0])
        if not elo_acc:
            continue

        xs = [e[0] for e in elo_acc]
        ys = [e[1] for e in elo_acc]
        ns = [e[2] for e in elo_acc]

        color = STRATEGY_COLORS.get(st, "#888")
        ax.plot(xs, ys, "o-", color=color, label=f"{sl(st)} (当前数据)",
                linewidth=2, markersize=7, zorder=3)

        # Annotate each point
        for x, y, n, m in elo_acc:
            ax.annotate(f"{y:.1f}%\n(n={n})", (x, y), textcoords="offset points",
                       xytext=(8, 4), fontsize=7, color=color)

    # Overlay early data for key strategies (dashed)
    for st in ["baseline_direct", "workflow", "agent_heuristic", "baseline_fewshot_pro"]:
        if st not in early_data:
            continue
        e = early_data[st]
        elo_acc = [(MODEL_ELO[m], acc) for m, acc in e.items() if m in MODEL_ELO]
        elo_acc.sort()
        if elo_acc:
            xs = [ea[0] for ea in elo_acc]
            ys = [ea[1] for ea in elo_acc]
            color = STRATEGY_COLORS.get(st, "#888")
            ax.plot(xs, ys, "s--", color=color, alpha=0.4, linewidth=1.5, markersize=5)

    # Add a small legend entry for early data line style
    from matplotlib.lines import Line2D
    ax.legend(fontsize=8, loc="upper left")
    ax.add_artist(ax.legend([Line2D([0], [0], color="gray", linestyle="--", alpha=0.4, marker="s")],
                            ["早期数据 (2026-03-23)"], fontsize=8, loc="lower right"))

    # X axis: model ELO with names
    elo_models = sorted(MODEL_ELO.items(), key=lambda x: x[1])
    ax.set_xticks([e for _, e in elo_models])
    ax.set_xticklabels([f"{m}\nELO {e}" for m, e in elo_models], fontsize=7, rotation=20, ha="right")
    ax.set_xlabel("模型Arena ELO (代表模型能力)", fontsize=11)
    ax.set_ylabel("执行准确率 (%)", fontsize=11)
    ax.set_title("H1: Spider Extra — 各策略准确率随模型能力变化\n(实线=当前全量数据, 虚线=早期小样本)", fontsize=13)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = OUTPUT_DIR / "H1_elo_growth_spider_extra.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── H2: 增长斜率对比 (按难度分面) ────────────────────────────────────
def plot_h2_growth_slope_by_difficulty(all_recs: list[dict]) -> Path:
    """每个难度级绘制策略增长斜率。使用Gemini FL 3代模型链。"""
    spider = [r for r in all_recs if r["dataset"] == "spider"]
    diffs = ["easy", "medium", "hard", "extra"]

    fig, axes = plt.subplots(1, 4, figsize=(20, 6), sharey=True)

    slope_data = {}  # (strategy, difficulty) -> slope

    for col, diff in enumerate(diffs):
        ax = axes[col]
        d_recs = [r for r in spider if r.get("difficulty") == diff]

        for st in MAIN_STRATEGIES:
            st_recs = [r for r in d_recs if r["strategy"] == st]
            elo_acc = []
            for m in GEMINI_FL_CHAIN:
                m_recs = [r for r in st_recs if r["model"] == m]
                acc = compute_accuracy(m_recs)
                if acc is not None:
                    elo_acc.append((MODEL_ELO[m], acc, len(m_recs)))

            if len(elo_acc) < 2:
                continue

            xs = np.array([e[0] for e in elo_acc])
            ys = np.array([e[1] for e in elo_acc])
            ns = [e[2] for e in elo_acc]

            color = STRATEGY_COLORS[st]
            ax.plot(xs, ys, "o-", color=color, label=sl(st), linewidth=2, markersize=8)

            # Error bars (Wilson CI)
            for x, y, n in zip(xs, ys, ns):
                nc = int(round(y * n / 100))
                lo, hi = wilson_ci(nc, n)
                ax.plot([x, x], [lo, hi], color=color, alpha=0.3, linewidth=2)

            # Linear regression for slope
            if len(elo_acc) >= 2:
                slope, intercept, r_val, p_val, std_err = sp_stats.linregress(xs, ys)
                slope_per_100elo = slope * 100  # pp per 100 ELO
                slope_data[(st, diff)] = slope_per_100elo

                # Draw regression line
                x_fit = np.linspace(xs.min() - 10, xs.max() + 10, 50)
                ax.plot(x_fit, intercept + slope * x_fit, "--", color=color, alpha=0.3, linewidth=1)

                # Annotate slope
                ax.text(0.05, 0.95 - MAIN_STRATEGIES.index(st) * 0.08,
                        f"{sl(st)}: {slope_per_100elo:+.1f}pp/100ELO",
                        transform=ax.transAxes, fontsize=8, color=color,
                        verticalalignment="top", fontweight="bold")

        ax.set_title(f"{diff}\n(n≈{len([r for r in d_recs if r['model']==GEMINI_FL_CHAIN[0]])})", fontsize=11)
        ax.grid(alpha=0.3)
        if col == 0:
            ax.set_ylabel("执行准确率 (%)")
            ax.legend(fontsize=8)

    fig.suptitle("H2: Spider — 各难度下策略的增长斜率 (Gemini FL 3代)\n"
                 "(斜率 = 模型能力每提升100 ELO带来的准确率提升pp)", fontsize=13, y=1.03)
    fig.tight_layout()
    out = OUTPUT_DIR / "H2_growth_slope_by_difficulty.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── H3: 跨数据集验证 — Agent vs Direct 准确率差随模型能力变化 ────────
def plot_h3_agent_vs_direct_gap(all_recs: list[dict]) -> Path:
    """猜想核心预测: Agent - Direct 的差值应随模型能力递增而从负变正。
    每个数据集一条线。"""
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), sharey=True)

    datasets = ["spider", "bird", "cosql"]
    subtitles = ["Spider (全难度)", "BIRD (全难度)", "CoSQL"]

    for col, (ds, title) in enumerate(zip(datasets, subtitles)):
        ax = axes[col]
        ds_recs = [r for r in all_recs if r["dataset"] == ds]
        models = sorted(set(r["model"] for r in ds_recs))

        gaps = []  # (elo, gap, n_direct, n_agent)
        for m in models:
            if m not in MODEL_ELO:
                continue
            direct_recs = [r for r in ds_recs if r["model"] == m and r["strategy"] == "baseline_direct"]
            agent_recs = [r for r in ds_recs if r["model"] == m and r["strategy"] == "agent_heuristic"]
            if not direct_recs or not agent_recs:
                continue

            acc_d = compute_accuracy(direct_recs)
            acc_a = compute_accuracy(agent_recs)
            gaps.append((MODEL_ELO[m], acc_a - acc_d, len(direct_recs), len(agent_recs), m))

        if not gaps:
            ax.set_title(f"{title}\n(数据不足)")
            continue

        gaps.sort(key=lambda x: x[0])
        xs = [g[0] for g in gaps]
        ys = [g[1] for g in gaps]

        # Color by sign
        colors = ["#2ca02c" if y >= 0 else "#d62728" for y in ys]
        ax.bar(range(len(gaps)), ys, color=colors, edgecolor="white", width=0.6)

        # Annotate
        for i, (elo, gap, nd, na, m) in enumerate(gaps):
            ax.text(i, gap + (0.5 if gap >= 0 else -0.5),
                    f"{gap:+.1f}pp\n{m[:18]}",
                    ha="center", va="bottom" if gap >= 0 else "top", fontsize=7)

        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xticks(range(len(gaps)))
        ax.set_xticklabels([f"ELO\n{g[0]}" for g in gaps], fontsize=8)
        ax.set_title(f"{title}", fontsize=12)
        ax.grid(alpha=0.3, axis="y")
        if col == 0:
            ax.set_ylabel("Agent − Direct 准确率差 (pp)\n(正=Agent更好, 负=Direct更好)")

    fig.suptitle("H3: Agent vs Direct 准确率差 随模型能力的变化\n"
                 "(猜想预测: 柱子应从负变正, 即Agent逐渐超越Direct)", fontsize=13, y=1.02)
    fig.tight_layout()
    out = OUTPUT_DIR / "H3_agent_vs_direct_gap.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── H4: Agent相对优势热力图 (难度×模型) ──────────────────────────────
def plot_h4_agent_advantage_heatmap(all_recs: list[dict]) -> Path:
    """行=难度, 列=模型(按ELO排序), 值=Agent准确率-Direct准确率"""
    spider = [r for r in all_recs if r["dataset"] == "spider"]
    diffs = ["easy", "medium", "hard", "extra"]
    models = [m for m in ["LongCat-Flash-Lite", "gemini-2.0-flash-lite", "gemini-2.5-flash-lite",
                           "gemini-3.1-flash-lite-preview", "gemini-3-flash-preview", "gemini-3.1-pro-preview"]
              if any(r["model"] == m for r in spider)]

    matrix = np.full((len(diffs), len(models)), np.nan)
    n_matrix = np.zeros((len(diffs), len(models)), dtype=int)

    for i, diff in enumerate(diffs):
        for j, m in enumerate(models):
            d_recs = [r for r in spider if r.get("difficulty") == diff and r["model"] == m
                      and r["strategy"] == "baseline_direct"]
            a_recs = [r for r in spider if r.get("difficulty") == diff and r["model"] == m
                      and r["strategy"] == "agent_heuristic"]
            if d_recs and a_recs:
                acc_d = compute_accuracy(d_recs)
                acc_a = compute_accuracy(a_recs)
                matrix[i, j] = acc_a - acc_d
                n_matrix[i, j] = min(len(d_recs), len(a_recs))

    fig, ax = plt.subplots(figsize=(max(10, len(models) * 2), 5))
    vmax = max(abs(np.nanmin(matrix)), abs(np.nanmax(matrix)), 5)
    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([f"{m}\nELO {MODEL_ELO.get(m,'?')}" for m in models], fontsize=8, rotation=20, ha="right")
    ax.set_yticks(range(len(diffs)))
    ax.set_yticklabels(diffs, fontsize=11)

    for i in range(len(diffs)):
        for j in range(len(models)):
            v = matrix[i, j]
            n = n_matrix[i, j]
            if not np.isnan(v):
                color = "white" if abs(v) > vmax * 0.6 else "black"
                ax.text(j, i, f"{v:+.1f}pp\n(n={n})", ha="center", va="center", fontsize=9, color=color)

    plt.colorbar(im, ax=ax, label="Agent − Direct (pp)")
    ax.set_title("H4: Spider — Agent相对Direct的准确率优势\n(绿=Agent更好, 红=Direct更好)", fontsize=13)
    ax.set_xlabel("模型 (按能力排序 →)")
    ax.set_ylabel("难度")

    fig.tight_layout()
    out = OUTPUT_DIR / "H4_agent_advantage_heatmap.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── H5: 早期 vs 全量数据对比 — 解释偏差来源 ─────────────────────────
def plot_h5_early_vs_current(all_recs: list[dict]) -> Path:
    """同一数据切片(Spider extra, 3个gemini-fl), 对比早期报告和当前全量的数值差异。"""
    early = {
        "baseline_direct": {"gemini-2.0-flash-lite": 57.06, "gemini-2.5-flash-lite": 55.28, "gemini-3.1-flash-lite-preview": 60.98},
        "workflow": {"gemini-2.0-flash-lite": 58.28, "gemini-2.5-flash-lite": 62.81, "gemini-3.1-flash-lite-preview": 68.31},
        "agent_heuristic": {"gemini-2.0-flash-lite": 52.47, "gemini-2.5-flash-lite": 58.02, "gemini-3.1-flash-lite-preview": 67.47},
        "baseline_fewshot_pro": {"gemini-2.0-flash-lite": 68.07, "gemini-2.5-flash-lite": 68.71, "gemini-3.1-flash-lite-preview": 66.06},
    }

    ds_extra = [r for r in all_recs if r["dataset"] == "spider" and r.get("difficulty") == "extra"]

    strats = ["baseline_direct", "workflow", "agent_heuristic", "baseline_fewshot_pro"]
    models = GEMINI_FL_CHAIN

    fig, axes = plt.subplots(1, len(strats), figsize=(5 * len(strats), 6), sharey=True)

    for col, st in enumerate(strats):
        ax = axes[col]
        early_vals = [early[st][m] for m in models]

        current_vals = []
        for m in models:
            recs = [r for r in ds_extra if r["model"] == m and r["strategy"] == st]
            current_vals.append(compute_accuracy(recs) if recs else None)

        x = np.arange(len(models))
        w = 0.35

        bars1 = ax.bar(x - w/2, early_vals, w, label="早期(03-23)", color="#ff9999", edgecolor="white")
        current_valid = [v if v is not None else 0 for v in current_vals]
        bars2 = ax.bar(x + w/2, current_valid, w, label="当前全量", color="#66b3ff", edgecolor="white")

        for i, (ev, cv) in enumerate(zip(early_vals, current_vals)):
            if cv is not None:
                diff = cv - ev
                ax.text(i, max(ev, cv) + 1, f"Δ={diff:+.1f}pp", ha="center", fontsize=8,
                        color="#d62728" if diff < -2 else "#2ca02c" if diff > 2 else "gray")

        # Compute slopes
        early_slope = (early_vals[-1] - early_vals[0]) / (MODEL_ELO[models[-1]] - MODEL_ELO[models[0]]) * 100
        if all(v is not None for v in current_vals):
            cur_slope = (current_vals[-1] - current_vals[0]) / (MODEL_ELO[models[-1]] - MODEL_ELO[models[0]]) * 100
            ax.text(0.5, 0.02, f"早期斜率: {early_slope:+.1f}pp/100ELO\n当前斜率: {cur_slope:+.1f}pp/100ELO",
                    transform=ax.transAxes, fontsize=8, ha="center", va="bottom",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8))

        ax.set_xticks(x)
        ax.set_xticklabels(["g2.0-fl\nELO1329", "g2.5-fl\nELO1368", "g3.1-fl\nELO1426"], fontsize=8)
        ax.set_title(sl(st), fontsize=12)
        if col == 0:
            ax.set_ylabel("执行准确率 (%)")
            ax.legend(fontsize=8)

    fig.suptitle("H5: Spider Extra — 早期小样本 vs 当前全量数据对比\n"
                 "(数值差异解释了为何早期看到Agent增长最快)", fontsize=13, y=1.03)
    fig.tight_layout()
    out = OUTPUT_DIR / "H5_early_vs_current.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── H6: CoSQL — Agent在对话场景的表现 ────────────────────────────────
def plot_h6_cosql_agent_advantage(all_recs: list[dict]) -> Path:
    """CoSQL是唯一Agent偶尔胜出的场景, 深入分析。"""
    cosql = [r for r in all_recs if r["dataset"] == "cosql"]
    models = sorted(set(r["model"] for r in cosql))
    models = [m for m in ["gemini-2.0-flash-lite", "gemini-2.5-flash-lite",
                           "gemini-3.1-flash-lite-preview", "deepseek-chat"] if m in set(r["model"] for r in cosql)]

    fig, ax = plt.subplots(figsize=(12, 6))

    for st in MAIN_STRATEGIES:
        elo_acc = []
        for m in models:
            if m not in MODEL_ELO:
                continue
            recs = [r for r in cosql if r["model"] == m and r["strategy"] == st]
            acc = compute_accuracy(recs)
            if acc is not None:
                elo_acc.append((MODEL_ELO[m], acc, len(recs), m))

        elo_acc.sort()
        if not elo_acc:
            continue

        xs = [e[0] for e in elo_acc]
        ys = [e[1] for e in elo_acc]
        color = STRATEGY_COLORS[st]
        ax.plot(xs, ys, "o-", color=color, label=sl(st), linewidth=2, markersize=8)

        for x, y, n, m in elo_acc:
            ax.annotate(f"{y:.1f}%\n(n={n})", (x, y), textcoords="offset points",
                       xytext=(8, 4), fontsize=8, color=color)

    ax.set_xticks([MODEL_ELO[m] for m in models])
    ax.set_xticklabels([f"{m}\nELO {MODEL_ELO[m]}" for m in models], fontsize=8, rotation=15)
    ax.set_xlabel("模型Arena ELO")
    ax.set_ylabel("执行准确率 (%)")
    ax.set_title("H6: CoSQL — Agent在对话场景的表现\n(Agent在Gemini系列上偶有优势, 但deepseek上崩溃)", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out = OUTPUT_DIR / "H6_cosql_agent_advantage.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── 汇总文本 ─────────────────────────────────────────────────────────
def write_summary(all_recs: list[dict]) -> Path:
    lines = []
    lines.append("=" * 70)
    lines.append("  猜想验证: Agent模式是否随模型能力提升获益最大?")
    lines.append("=" * 70)
    lines.append("")
    lines.append("猜想: Agent准确率增长斜率最陡, 将在强模型时代超越其他策略")
    lines.append("")

    # Compute slopes for Spider by difficulty
    spider = [r for r in all_recs if r["dataset"] == "spider"]

    lines.append("--- Spider 增长斜率 (pp/100ELO, Gemini FL 3代) ---")
    for diff in ["easy", "medium", "hard", "extra", "ALL"]:
        d_recs = spider if diff == "ALL" else [r for r in spider if r.get("difficulty") == diff]
        slopes = {}
        for st in MAIN_STRATEGIES:
            elo_acc = []
            for m in GEMINI_FL_CHAIN:
                recs = [r for r in d_recs if r["model"] == m and r["strategy"] == st]
                acc = compute_accuracy(recs)
                if acc is not None:
                    elo_acc.append((MODEL_ELO[m], acc))
            if len(elo_acc) >= 2:
                xs = [e[0] for e in elo_acc]
                ys = [e[1] for e in elo_acc]
                slope = sp_stats.linregress(xs, ys).slope * 100
                slopes[st] = slope

        items = "  ".join(f"{sl(st)}: {slopes[st]:+.1f}" for st in MAIN_STRATEGIES if st in slopes)
        lines.append(f"  {diff:8s}: {items}")

    lines.append("")

    # Early vs current slopes
    early = {
        "baseline_direct": {"gemini-2.0-flash-lite": 57.06, "gemini-3.1-flash-lite-preview": 60.98},
        "workflow": {"gemini-2.0-flash-lite": 58.28, "gemini-3.1-flash-lite-preview": 68.31},
        "agent_heuristic": {"gemini-2.0-flash-lite": 52.47, "gemini-3.1-flash-lite-preview": 67.47},
    }
    lines.append("--- 早期 vs 当前 增长斜率 (Spider extra, pp/100ELO) ---")
    for st in MAIN_STRATEGIES:
        e = early[st]
        early_slope = (e["gemini-3.1-flash-lite-preview"] - e["gemini-2.0-flash-lite"]) / (1426 - 1329) * 100
        ds_extra = [r for r in spider if r.get("difficulty") == "extra"]
        m1_recs = [r for r in ds_extra if r["model"] == "gemini-2.0-flash-lite" and r["strategy"] == st]
        m3_recs = [r for r in ds_extra if r["model"] == "gemini-3.1-flash-lite-preview" and r["strategy"] == st]
        if m1_recs and m3_recs:
            cur_slope = (compute_accuracy(m3_recs) - compute_accuracy(m1_recs)) / (1426 - 1329) * 100
            lines.append(f"  {sl(st):12s}: 早期={early_slope:+.1f}  当前={cur_slope:+.1f}  差异={cur_slope-early_slope:+.1f}")

    lines.append("")

    # CoSQL: Agent vs Direct
    lines.append("--- CoSQL Agent vs Direct ---")
    cosql = [r for r in all_recs if r["dataset"] == "cosql"]
    for m in ["gemini-2.0-flash-lite", "gemini-2.5-flash-lite", "gemini-3.1-flash-lite-preview", "deepseek-chat"]:
        d = compute_accuracy([r for r in cosql if r["model"] == m and r["strategy"] == "baseline_direct"])
        a = compute_accuracy([r for r in cosql if r["model"] == m and r["strategy"] == "agent_heuristic"])
        if d is not None and a is not None:
            lines.append(f"  {m:35s}: Direct={d:.1f}%  Agent={a:.1f}%  差={a-d:+.1f}pp")

    lines.append("")
    lines.append("=" * 70)
    lines.append("  结论")
    lines.append("=" * 70)
    lines.append("")
    lines.append("1. 猜想在全量数据中未得到验证 — 在绝大多数场景下, Direct优于Agent")
    lines.append("2. Agent增长斜率在Spider extra上并非最陡 (当前数据)")
    lines.append("3. 早期验证之所以\"对\", 是因小样本偏差+评估变化导致数值刚好呈递增")
    lines.append("4. 唯一部分支持猜想的场景: CoSQL对话场景中Gemini模型上Agent偶有优势")
    lines.append("5. 如果猜想的前提\"模型需跨越工具使用能力阈值\"成立, 那当前模型可能还未到阈值")

    out = OUTPUT_DIR / "hypothesis_validation_summary.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


# ── Main ──────────────────────────────────────────────────────────────
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("加载数据...")
    all_recs = load_records()
    print(f"  总记录: {len(all_recs)}")

    charts = []

    print("H1: ELO增长图 (Spider extra)...")
    p = plot_h1_elo_growth_spider_extra(all_recs)
    if p.exists(): charts.append(p); print(f"  → {p.name}")

    print("H2: 增长斜率 (按难度)...")
    p = plot_h2_growth_slope_by_difficulty(all_recs)
    if p.exists(): charts.append(p); print(f"  → {p.name}")

    print("H3: Agent vs Direct gap...")
    p = plot_h3_agent_vs_direct_gap(all_recs)
    if p.exists(): charts.append(p); print(f"  → {p.name}")

    print("H4: Agent优势热力图...")
    p = plot_h4_agent_advantage_heatmap(all_recs)
    if p.exists(): charts.append(p); print(f"  → {p.name}")

    print("H5: 早期 vs 全量...")
    p = plot_h5_early_vs_current(all_recs)
    if p.exists(): charts.append(p); print(f"  → {p.name}")

    print("H6: CoSQL特殊现象...")
    p = plot_h6_cosql_agent_advantage(all_recs)
    if p.exists(): charts.append(p); print(f"  → {p.name}")

    print("汇总文本...")
    p = write_summary(all_recs)
    if p.exists(): charts.append(p); print(f"  → {p.name}")

    print(f"\n完成! 共 {len(charts)} 个文件 → {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
