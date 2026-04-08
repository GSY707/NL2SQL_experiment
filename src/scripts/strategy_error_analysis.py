"""策略×错误类型深度分析：分析不同策略如何影响各类错误的产生和消除。

数据来源:
  - report/reflection_analysis/error_analysis_records.jsonl (错误记录，含strategy/model/error_family/mechanism)
  - report/latest_sample_records.jsonl (全量记录含成功)

输出到: report/charts/strategy_error_analysis/
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# ── CJK font ─────────────────────────────────────────────────────────
def _setup_cjk_font() -> None:
    import matplotlib.font_manager as fm
    for name in ["SimHei", "Microsoft YaHei", "Noto Sans CJK SC", "WenQuanYi Micro Hei"]:
        if name in {f.name for f in fm.fontManager.ttflist}:
            matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return

_setup_cjk_font()

# ── Constants ─────────────────────────────────────────────────────────
PROJECT = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = PROJECT / "report" / "reflection_analysis"
LATEST_RECORDS = PROJECT / "report" / "latest_sample_records.jsonl"
ERROR_RECORDS = ANALYSIS_DIR / "error_analysis_records.jsonl"
OUTPUT_DIR = PROJECT / "report" / "charts" / "strategy_error_analysis"

DATASETS = ["spider", "bird", "cosql"]
DIFFICULTY_ORDER = {
    "spider": ["easy", "medium", "hard", "extra"],
    "bird": ["simple", "moderate", "challenging"],
}

ERROR_FAMILY_ORDER = ["连接", "过滤", "列引用", "逻辑", "分组", "聚合", "去重/集合", "结构", "评估/数据", "其他"]
ERROR_FAMILY_COLORS = {
    "连接": "#2b79b3", "过滤": "#9bb7d9", "列引用": "#ff7f0e", "逻辑": "#ffb870",
    "分组": "#2ca02c", "聚合": "#98d784", "去重/集合": "#d62728", "结构": "#ff9896",
    "评估/数据": "#9467bd", "其他": "#c5b0d5",
}
MECHANISM_ORDER = [
    "reasoning_failure", "insufficient_information",
    "sql_construction_or_execution", "evaluation_or_annotation_issue", "other_or_unclear",
]
MECHANISM_LABELS = {
    "reasoning_failure": "推理失败", "insufficient_information": "信息不足",
    "sql_construction_or_execution": "SQL构造/执行", "evaluation_or_annotation_issue": "评估/标注",
    "other_or_unclear": "其他/不确定",
}
MECHANISM_COLORS = {
    "reasoning_failure": "#e74c3c", "insufficient_information": "#3498db",
    "sql_construction_or_execution": "#e67e22", "evaluation_or_annotation_issue": "#9b59b6",
    "other_or_unclear": "#95a5a6",
}

# 策略显示名和分类
STRATEGY_LABELS = {
    "baseline_direct": "Direct",
    "baseline_fewshot": "Few-shot",
    "baseline_fewshot_pro": "Few-shot+",
    "baseline_cot": "CoT",
    "self_correction": "Self-Corr",
    "workflow": "Workflow",
    "agent_heuristic": "Agent",
    "agent_multi_role": "Multi-Role",
    "framework_vanna": "Vanna",
}
# 策略从简单到复杂排序 (用于x轴排列)
STRATEGY_COMPLEXITY_ORDER = [
    "baseline_direct", "baseline_fewshot", "baseline_fewshot_pro",
    "self_correction", "framework_vanna",
    "workflow", "agent_heuristic", "agent_multi_role",
]
STRATEGY_COLORS = {
    "baseline_direct": "#1f77b4", "baseline_fewshot": "#aec7e8",
    "baseline_fewshot_pro": "#ff7f0e", "baseline_cot": "#ffbb78",
    "self_correction": "#2ca02c", "framework_vanna": "#98df8a",
    "workflow": "#d62728", "agent_heuristic": "#ff9896",
    "agent_multi_role": "#9467bd",
}


# ── Data Loading ──────────────────────────────────────────────────────
def load_error_records() -> list[dict]:
    rows = []
    if ERROR_RECORDS.exists():
        for line in ERROR_RECORDS.read_text("utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_latest_records() -> list[dict]:
    rows = []
    if LATEST_RECORDS.exists():
        for line in LATEST_RECORDS.read_text("utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def strat_label(s: str) -> str:
    return STRATEGY_LABELS.get(s, s)


def ordered_strategies(strategies: set[str]) -> list[str]:
    """Return strategies in complexity order, filtered to those present."""
    return [s for s in STRATEGY_COMPLEXITY_ORDER if s in strategies]


# ── Chart S1: 每个策略的错误类型分布 (堆叠柱状图) ─────────────────────
def plot_s1_strategy_error_profile(dataset: str, error_recs: list[dict], all_recs: list[dict]) -> Path:
    """每个策略一根柱，展示其错误中各error_family的占比构成。"""
    ds_err = [r for r in error_recs if r["dataset"] == dataset]
    if not ds_err:
        return Path()

    strats = ordered_strategies({r["strategy"] for r in ds_err})
    if not strats:
        return Path()

    # Weighted error family per strategy
    strat_weights: dict[str, dict[str, float]] = {s: defaultdict(float) for s in strats}
    strat_total_w: dict[str, float] = {s: 0.0 for s in strats}

    for r in ds_err:
        s = r["strategy"]
        if s not in strat_weights:
            continue
        for ew in r.get("error_family_weights", []):
            label = ew["label"]
            w = ew["weight"]
            strat_weights[s][label] += w
            strat_total_w[s] += w

    fig, ax = plt.subplots(figsize=(max(10, len(strats) * 1.5), 7))
    x = np.arange(len(strats))
    width = 0.6
    bottoms = np.zeros(len(strats))

    for fam in ERROR_FAMILY_ORDER:
        vals = []
        for s in strats:
            total = strat_total_w[s]
            vals.append(strat_weights[s].get(fam, 0) / total * 100 if total > 0 else 0)
        vals = np.array(vals)
        bars = ax.bar(x, vals, width, bottom=bottoms, label=fam,
                      color=ERROR_FAMILY_COLORS.get(fam, "#888"))
        # 标注 > 5% 的部分
        for i, v in enumerate(vals):
            if v > 5:
                ax.text(i, bottoms[i] + v / 2, f"{v:.1f}%", ha="center", va="center", fontsize=8)
        bottoms += vals

    # 在柱顶标注总错误数
    ds_all = [r for r in all_recs if r["dataset"] == dataset]
    for i, s in enumerate(strats):
        n_err = sum(1 for r in ds_err if r["strategy"] == s)
        n_all = sum(1 for r in ds_all if r["strategy"] == s)
        rate = n_err / n_all * 100 if n_all > 0 else 0
        ax.text(i, 102, f"{n_err}/{n_all}\n({rate:.0f}%)", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([strat_label(s) for s in strats], fontsize=10)
    ax.set_ylabel("错误类型占比 (%)")
    ax.set_title(f"{dataset.upper()} — 各策略的错误类型构成", fontsize=14)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax.set_ylim(0, 115)

    fig.tight_layout()
    out = OUTPUT_DIR / f"S1_strategy_error_profile_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart S2: 策略间错误类型差异 (相对于Direct的偏差) ─────────────────
def plot_s2_strategy_diff_vs_direct(dataset: str, error_recs: list[dict], all_recs: list[dict]) -> Path:
    """以Direct为基线，计算每个策略的各类错误率(per total attempts)与Direct的差值。"""
    ds_err = [r for r in error_recs if r["dataset"] == dataset]
    ds_all = [r for r in all_recs if r["dataset"] == dataset]
    if not ds_err:
        return Path()

    strats = ordered_strategies({r["strategy"] for r in ds_err})
    if "baseline_direct" not in strats:
        return Path()

    # Per-strategy per-family: count weighted errors / total attempts → rate
    def compute_family_rates(strategy: str) -> dict[str, float]:
        err_s = [r for r in ds_err if r["strategy"] == strategy]
        all_s = [r for r in ds_all if r["strategy"] == strategy]
        n = len(all_s)
        if n == 0:
            return {}
        fam_w: dict[str, float] = defaultdict(float)
        for r in err_s:
            for ew in r.get("error_family_weights", []):
                fam_w[ew["label"]] += ew["weight"]
        return {f: fam_w.get(f, 0) / n * 100 for f in ERROR_FAMILY_ORDER}

    direct_rates = compute_family_rates("baseline_direct")
    if not direct_rates:
        return Path()

    other_strats = [s for s in strats if s != "baseline_direct"]
    if not other_strats:
        return Path()

    fig, axes = plt.subplots(1, len(other_strats), figsize=(4 * len(other_strats), 7), sharey=True)
    if len(other_strats) == 1:
        axes = [axes]

    for idx, s in enumerate(other_strats):
        ax = axes[idx]
        s_rates = compute_family_rates(s)
        diffs = {}
        for fam in ERROR_FAMILY_ORDER:
            diffs[fam] = s_rates.get(fam, 0) - direct_rates.get(fam, 0)

        # Sort by diff magnitude
        sorted_fams = sorted(ERROR_FAMILY_ORDER, key=lambda f: diffs[f])
        y = np.arange(len(sorted_fams))
        vals = [diffs[f] for f in sorted_fams]
        colors = [ERROR_FAMILY_COLORS.get(f, "#888") for f in sorted_fams]

        ax.barh(y, vals, color=colors, height=0.6, edgecolor="white", linewidth=0.5)
        ax.set_yticks(y)
        if idx == 0:
            ax.set_yticklabels(sorted_fams, fontsize=9)
        else:
            ax.set_yticklabels([])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("错误率差值 (pp vs Direct)")

        # Total error rate diff
        total_s = sum(s_rates.values())
        total_d = sum(direct_rates.values())
        ax.set_title(f"{strat_label(s)}\n总错误率: {total_s:.1f}% (Direct: {total_d:.1f}%)", fontsize=10)

        for i, v in enumerate(vals):
            if abs(v) > 0.3:
                ax.text(v + (0.1 if v > 0 else -0.1), i,
                        f"{v:+.1f}", ha="left" if v > 0 else "right", va="center", fontsize=7)

    fig.suptitle(f"{dataset.upper()} — 各策略相对Direct的错误类型偏差 (pp)", fontsize=13)
    fig.tight_layout()
    out = OUTPUT_DIR / f"S2_strategy_diff_vs_direct_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart S3: 策略×困难度交叉 — 错误率热力图 ─────────────────────────
def plot_s3_strategy_difficulty_heatmap(dataset: str, error_recs: list[dict], all_recs: list[dict]) -> Path:
    """行=策略，列=难度，值=错误率。"""
    diffs = DIFFICULTY_ORDER.get(dataset, [])
    if not diffs:
        return Path()

    ds_err = [r for r in error_recs if r["dataset"] == dataset]
    ds_all = [r for r in all_recs if r["dataset"] == dataset]
    strats = ordered_strategies({r["strategy"] for r in ds_err})
    if not strats:
        return Path()

    matrix = np.full((len(strats), len(diffs)), np.nan)
    counts = np.zeros((len(strats), len(diffs)), dtype=int)

    for i, s in enumerate(strats):
        for j, d in enumerate(diffs):
            n_err = sum(1 for r in ds_err if r["strategy"] == s and r.get("difficulty") == d)
            n_all = sum(1 for r in ds_all if r["strategy"] == s and r.get("difficulty") == d)
            if n_all > 0:
                matrix[i, j] = n_err / n_all * 100
                counts[i, j] = n_all

    fig, ax = plt.subplots(figsize=(max(8, len(diffs) * 2.5), max(5, len(strats) * 0.8)))
    im = ax.imshow(matrix, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=100)

    ax.set_xticks(range(len(diffs)))
    ax.set_xticklabels(diffs, fontsize=11)
    ax.set_yticks(range(len(strats)))
    ax.set_yticklabels([strat_label(s) for s in strats], fontsize=11)

    for i in range(len(strats)):
        for j in range(len(diffs)):
            val = matrix[i, j]
            cnt = counts[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.1f}%\n(n={cnt})", ha="center", va="center",
                        fontsize=9, color="white" if val > 55 else "black")

    plt.colorbar(im, ax=ax, label="错误率 (%)")
    ax.set_title(f"{dataset.upper()} — 策略×难度 错误率热力图", fontsize=13)

    fig.tight_layout()
    out = OUTPUT_DIR / f"S3_strategy_difficulty_heatmap_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart S4: 策略×难度 — 各难度下不同策略的错误类型对比 ─────────────
def plot_s4_strategy_error_by_difficulty(dataset: str, error_recs: list[dict], all_recs: list[dict]) -> Path:
    """对每个难度级，展示各策略的错误类型构成(小多图)。"""
    diffs = DIFFICULTY_ORDER.get(dataset, [])
    if not diffs:
        return Path()

    ds_err = [r for r in error_recs if r["dataset"] == dataset]
    strats = ordered_strategies({r["strategy"] for r in ds_err})
    if not strats:
        return Path()

    ncols = len(diffs)
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 7), sharey=True)
    if ncols == 1:
        axes = [axes]

    for col, d in enumerate(diffs):
        ax = axes[col]
        d_err = [r for r in ds_err if r.get("difficulty") == d]
        active_strats = [s for s in strats if any(r["strategy"] == s for r in d_err)]
        if not active_strats:
            ax.set_title(f"{d}\n(无数据)")
            continue

        x = np.arange(len(active_strats))
        width = 0.65
        bottoms = np.zeros(len(active_strats))

        for fam in ERROR_FAMILY_ORDER:
            vals = []
            for s in active_strats:
                s_err = [r for r in d_err if r["strategy"] == s]
                total_w = sum(ew["weight"] for r in s_err for ew in r.get("error_family_weights", []))
                fam_w = sum(ew["weight"] for r in s_err for ew in r.get("error_family_weights", [])
                            if ew["label"] == fam)
                vals.append(fam_w / total_w * 100 if total_w > 0 else 0)
            vals = np.array(vals)
            ax.bar(x, vals, width, bottom=bottoms, label=fam if col == 0 else "",
                   color=ERROR_FAMILY_COLORS.get(fam, "#888"))
            bottoms += vals

        ax.set_xticks(x)
        ax.set_xticklabels([strat_label(s) for s in active_strats], rotation=45, ha="right", fontsize=8)
        n_total = len(d_err)
        ax.set_title(f"{d} (错误数={n_total})", fontsize=11)
        if col == 0:
            ax.set_ylabel("错误类型占比 (%)")
        ax.set_ylim(0, 105)

    fig.suptitle(f"{dataset.upper()} — 各难度下不同策略的错误类型构成", fontsize=13, y=1.02)
    axes[0].legend(loc="upper left", bbox_to_anchor=(-0.3, -0.15), ncol=5, fontsize=8)
    fig.tight_layout()
    out = OUTPUT_DIR / f"S4_strategy_error_by_difficulty_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart S5: 逐样本策略切换 — 错误类型转移矩阵 ─────────────────────
def plot_s5_error_transition_matrix(dataset: str, error_recs: list[dict], all_recs: list[dict]) -> Path:
    """比较Direct vs Agent/Workflow：同一样本同一模型，Direct出错的错误类型 → 切换策略后的效果。
    矩阵: 行=Direct的错误类型, 列=切换后的结果(修复/类型变化/保持)。"""
    ds_err = [r for r in error_recs if r["dataset"] == dataset]
    ds_all = [r for r in all_recs if r["dataset"] == dataset]

    # Build lookup: (model, sample_id, strategy) -> record
    err_lookup: dict[tuple, dict] = {}
    for r in ds_err:
        key = (r["model"], r["sample_id"], r["strategy"])
        err_lookup[key] = r

    all_lookup: dict[tuple, dict] = {}
    for r in ds_all:
        key = (r["model"], r["sample_id"], r["strategy"])
        all_lookup[key] = r

    targets = ["agent_heuristic", "workflow"]
    target_names = {"agent_heuristic": "Agent", "workflow": "Workflow"}
    available_targets = [t for t in targets
                         if any(r["strategy"] == t for r in ds_all)]
    if not available_targets:
        return Path()

    fig, axes = plt.subplots(1, len(available_targets),
                             figsize=(8 * len(available_targets), 7))
    if len(available_targets) == 1:
        axes = [axes]

    fams = ERROR_FAMILY_ORDER

    for idx, target in enumerate(available_targets):
        ax = axes[idx]
        # For each pair (model, sample) where Direct has an error
        # Check what happens with the target strategy
        # Results: "修复", or the new error family, or "same"
        result_cols = ["修复(正确)"] + fams

        matrix = np.zeros((len(fams), len(result_cols)))

        direct_err_keys = [(m, sid) for (m, sid, s), r in err_lookup.items()
                           if s == "baseline_direct" and r["dataset"] == dataset]

        for m, sid in direct_err_keys:
            direct_rec = err_lookup.get((m, sid, "baseline_direct"))
            if not direct_rec:
                continue
            direct_fam = direct_rec["primary_error_family"]
            if direct_fam not in fams:
                continue
            row_idx = fams.index(direct_fam)

            target_all_rec = all_lookup.get((m, sid, target))
            if target_all_rec is None:
                continue  # no matching target experiment

            target_err_rec = err_lookup.get((m, sid, target))
            if target_err_rec is None:
                # Target succeeded → fixed
                matrix[row_idx, 0] += 1
            else:
                # Target also failed → which family?
                target_fam = target_err_rec["primary_error_family"]
                if target_fam in fams:
                    col_idx = 1 + fams.index(target_fam)
                    matrix[row_idx, col_idx] += 1

        # Normalize rows to percentage
        row_sums = matrix.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1
        matrix_pct = matrix / row_sums * 100

        im = ax.imshow(matrix_pct, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=100)
        ax.set_xticks(range(len(result_cols)))
        xlabels = result_cols.copy()
        xlabels[0] = "✓ 修复"
        ax.set_xticklabels(xlabels, rotation=60, ha="right", fontsize=8)
        ax.set_yticks(range(len(fams)))
        ax.set_yticklabels([f"{f} (n={int(matrix[i].sum())})" for i, f in enumerate(fams)], fontsize=9)

        for i in range(len(fams)):
            for j in range(len(result_cols)):
                val = matrix_pct[i, j]
                cnt = int(matrix[i, j])
                if cnt > 0:
                    color = "white" if val > 40 else "black"
                    if j == 0:
                        color = "darkgreen" if val > 20 else "black"
                    ax.text(j, i, f"{val:.0f}%\n({cnt})", ha="center", va="center",
                            fontsize=7, color=color, fontweight="bold" if j == 0 else "normal")

        ax.set_title(f"Direct → {target_names[target]}", fontsize=12)
        ax.set_xlabel("切换后结果")
        if idx == 0:
            ax.set_ylabel("Direct的错误类型")

    fig.suptitle(f"{dataset.upper()} — 策略切换后的错误类型转移\n(行=Direct错误类型, 列=切换后结果, 修复=策略切换后该样本答对)",
                 fontsize=12, y=1.04)
    fig.tight_layout()
    out = OUTPUT_DIR / f"S5_error_transition_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart S6: 策略对特定错误类型的修复/恶化率 ────────────────────────
def plot_s6_strategy_fix_degrade_rate(dataset: str, error_recs: list[dict], all_recs: list[dict]) -> Path:
    """对每种错误类型, 计算各策略相对Direct的修复率(Direct错→策略对)和恶化率(Direct对→策略错)。"""
    ds_err = [r for r in error_recs if r["dataset"] == dataset]
    ds_all = [r for r in all_recs if r["dataset"] == dataset]

    err_lookup: dict[tuple, dict] = {}
    for r in ds_err:
        err_lookup[(r["model"], r["sample_id"], r["strategy"])] = r

    all_lookup: dict[tuple, dict] = {}
    for r in ds_all:
        all_lookup[(r["model"], r["sample_id"], r["strategy"])] = r

    strats = ordered_strategies({r["strategy"] for r in ds_err})
    other_strats = [s for s in strats if s != "baseline_direct"]
    if not other_strats:
        return Path()

    fams = ERROR_FAMILY_ORDER

    # For each (model, sample), check Direct result and target result
    direct_pairs = set()
    for (m, sid, s) in all_lookup:
        if s == "baseline_direct":
            direct_pairs.add((m, sid))

    fix_rates: dict[str, dict[str, float]] = {s: {} for s in other_strats}
    degrade_rates: dict[str, dict[str, float]] = {s: {} for s in other_strats}

    for target in other_strats:
        for fam in fams:
            direct_err_fam = 0  # Direct had this error type
            fixed_by_target = 0  # Target fixed it
            direct_ok = 0  # Direct was correct
            degraded_to_fam = 0  # Target introduced this error type

            for m, sid in direct_pairs:
                d_err = err_lookup.get((m, sid, "baseline_direct"))
                t_all = all_lookup.get((m, sid, target))
                if t_all is None:
                    continue

                t_err = err_lookup.get((m, sid, target))

                if d_err and d_err["primary_error_family"] == fam:
                    direct_err_fam += 1
                    if t_err is None:
                        fixed_by_target += 1

                if d_err is None:
                    direct_ok += 1
                    if t_err and t_err["primary_error_family"] == fam:
                        degraded_to_fam += 1

            fix_rates[target][fam] = fixed_by_target / direct_err_fam * 100 if direct_err_fam > 0 else 0
            degrade_rates[target][fam] = degraded_to_fam / direct_ok * 100 if direct_ok > 0 else 0

    # Plot: grouped bar chart, one subplot per target strategy
    ncols = min(len(other_strats), 4)
    nrows = (len(other_strats) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(6 * ncols, 6 * nrows), squeeze=False)

    for idx, target in enumerate(other_strats):
        row, col = divmod(idx, ncols)
        ax = axes[row][col]

        y = np.arange(len(fams))
        fix_vals = [fix_rates[target].get(f, 0) for f in fams]
        deg_vals = [-degrade_rates[target].get(f, 0) for f in fams]  # negative for left

        ax.barh(y, fix_vals, height=0.4, color="#27ae60", label="修复率")
        ax.barh(y + 0.4, deg_vals, height=0.4, color="#e74c3c", label="恶化率")

        ax.set_yticks(y + 0.2)
        ax.set_yticklabels(fams, fontsize=9)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("修复率 (%) ← 恶化 | 修复 →")
        ax.set_title(f"Direct → {strat_label(target)}", fontsize=11)
        ax.legend(fontsize=8, loc="lower right")

        for i, (fv, dv) in enumerate(zip(fix_vals, deg_vals)):
            if fv > 0.5:
                ax.text(fv + 0.3, i, f"{fv:.1f}%", va="center", fontsize=7)
            if dv < -0.05:
                ax.text(dv - 0.3, i + 0.4, f"{-dv:.2f}%", va="center", ha="right", fontsize=7)

    # Hide unused subplots
    for idx in range(len(other_strats), nrows * ncols):
        row, col = divmod(idx, ncols)
        axes[row][col].set_visible(False)

    fig.suptitle(f"{dataset.upper()} — 各策略对各错误类型的修复/恶化率\n(相对Direct基线, 修复=Direct错→策略对, 恶化=Direct对→策略错)",
                 fontsize=12, y=1.02)
    fig.tight_layout()
    out = OUTPUT_DIR / f"S6_fix_degrade_rate_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart S7: 策略的"独占修复"能力 — 只有该策略能做对的样本 ─────────
def plot_s7_unique_fix(dataset: str, error_recs: list[dict], all_recs: list[dict]) -> Path:
    """对每个样本×模型，找出只有单一策略能做对的情况，分析这些独占修复的错误类型。"""
    ds_all = [r for r in all_recs if r["dataset"] == dataset]
    ds_err = [r for r in error_recs if r["dataset"] == dataset]

    # Build: (model, sample_id) -> {strategy: is_correct}
    pair_results: dict[tuple, dict[str, bool]] = defaultdict(dict)
    for r in ds_all:
        key = (r["model"], r["sample_id"])
        is_correct = (r["model"], r["sample_id"], r["strategy"]) not in {
            (er["model"], er["sample_id"], er["strategy"]) for er in ds_err
        }
        pair_results[key][r["strategy"]] = is_correct

    strats = ordered_strategies({r["strategy"] for r in ds_all})
    if len(strats) < 2:
        return Path()

    # For each (model, sample), find strategies that uniquely solved it
    unique_fix: dict[str, list[tuple]] = {s: [] for s in strats}
    for (m, sid), results in pair_results.items():
        correct_strats = [s for s, ok in results.items() if ok]
        if len(correct_strats) == 1 and correct_strats[0] in unique_fix:
            unique_fix[correct_strats[0]].append((m, sid))

    # Get the error types of these samples (from other strategies that failed)
    err_lookup: dict[tuple, dict] = {}
    for r in ds_err:
        err_lookup[(r["model"], r["sample_id"], r["strategy"])] = r

    strat_fam_counts: dict[str, Counter] = {s: Counter() for s in strats}
    strat_total: dict[str, int] = {}

    for s in strats:
        strat_total[s] = len(unique_fix[s])
        for m, sid in unique_fix[s]:
            # What error type did other strategies produce?
            other_fams = []
            for other_s in strats:
                if other_s == s:
                    continue
                rec = err_lookup.get((m, sid, other_s))
                if rec:
                    other_fams.append(rec["primary_error_family"])
            # Most common error type from others
            if other_fams:
                most_common = Counter(other_fams).most_common(1)[0][0]
                strat_fam_counts[s][most_common] += 1

    active_strats = [s for s in strats if strat_total[s] > 0]
    if not active_strats:
        return Path()

    fig, ax = plt.subplots(figsize=(max(10, len(active_strats) * 1.5), 7))
    x = np.arange(len(active_strats))
    width = 0.6
    bottoms = np.zeros(len(active_strats))

    for fam in ERROR_FAMILY_ORDER:
        vals = []
        for s in active_strats:
            total = strat_total[s]
            vals.append(strat_fam_counts[s].get(fam, 0) / total * 100 if total > 0 else 0)
        vals = np.array(vals)
        ax.bar(x, vals, width, bottom=bottoms, label=fam,
               color=ERROR_FAMILY_COLORS.get(fam, "#888"))
        bottoms += vals

    ax.set_xticks(x)
    xlabels = [f"{strat_label(s)}\n(n={strat_total[s]})" for s in active_strats]
    ax.set_xticklabels(xlabels, fontsize=10)
    ax.set_ylabel("错误类型占比 (%)")
    ax.set_title(f"{dataset.upper()} — 各策略\"独占修复\"的样本特征\n(其他策略全部错误，仅该策略做对时，错误类型来源分析)", fontsize=12)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax.set_ylim(0, 110)

    fig.tight_layout()
    out = OUTPUT_DIR / f"S7_unique_fix_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart S8: 策略对归因机制的影响 ───────────────────────────────────
def plot_s8_strategy_mechanism_profile(dataset: str, error_recs: list[dict], all_recs: list[dict]) -> Path:
    """每个策略的错误归因机制构成。"""
    ds_err = [r for r in error_recs if r["dataset"] == dataset]
    if not ds_err:
        return Path()

    strats = ordered_strategies({r["strategy"] for r in ds_err})

    strat_mech_w: dict[str, dict[str, float]] = {s: defaultdict(float) for s in strats}
    strat_total_w: dict[str, float] = {s: 0.0 for s in strats}

    for r in ds_err:
        s = r["strategy"]
        if s not in strat_mech_w:
            continue
        for mw in r.get("mechanism_top_levels", []):
            label = mw["label"]
            w = mw["weight"]
            strat_mech_w[s][label] += w
            strat_total_w[s] += w

    fig, ax = plt.subplots(figsize=(max(10, len(strats) * 1.5), 7))
    x = np.arange(len(strats))
    width = 0.6
    bottoms = np.zeros(len(strats))

    for mech in MECHANISM_ORDER:
        vals = []
        for s in strats:
            total = strat_total_w[s]
            vals.append(strat_mech_w[s].get(mech, 0) / total * 100 if total > 0 else 0)
        vals = np.array(vals)
        bars = ax.bar(x, vals, width, bottom=bottoms,
                      label=MECHANISM_LABELS.get(mech, mech),
                      color=MECHANISM_COLORS.get(mech, "#888"))
        for i, v in enumerate(vals):
            if v > 5:
                ax.text(i, bottoms[i] + v / 2, f"{v:.1f}%", ha="center", va="center", fontsize=8)
        bottoms += vals

    ds_all = [r for r in all_recs if r["dataset"] == dataset]
    for i, s in enumerate(strats):
        n_err = sum(1 for r in ds_err if r["strategy"] == s)
        n_all = sum(1 for r in ds_all if r["strategy"] == s)
        ax.text(i, 102, f"错误: {n_err}/{n_all}", ha="center", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([strat_label(s) for s in strats], fontsize=10)
    ax.set_ylabel("归因机制占比 (%)")
    ax.set_title(f"{dataset.upper()} — 各策略的错误归因机制构成", fontsize=14)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    ax.set_ylim(0, 115)

    fig.tight_layout()
    out = OUTPUT_DIR / f"S8_strategy_mechanism_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart S9: 策略"偏科"雷达图 ──────────────────────────────────────
def plot_s9_strategy_specialization_radar(dataset: str, error_recs: list[dict], all_recs: list[dict]) -> Path:
    """每个策略一条雷达线，各维度是各错误类型的错误率(per attempt)。展示哪个策略在哪类错误上特别弱/强。"""
    ds_err = [r for r in error_recs if r["dataset"] == dataset]
    ds_all = [r for r in all_recs if r["dataset"] == dataset]

    strats = ordered_strategies({r["strategy"] for r in ds_err})
    # Only show strategies with >= 100 attempts for stable radar
    strats = [s for s in strats if sum(1 for r in ds_all if r["strategy"] == s) >= 100]
    if len(strats) < 2:
        return Path()

    fams = ERROR_FAMILY_ORDER
    N = len(fams)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    colors = plt.cm.tab10(np.linspace(0, 1, len(strats)))

    for i, s in enumerate(strats):
        s_err = [r for r in ds_err if r["strategy"] == s]
        n_all = sum(1 for r in ds_all if r["strategy"] == s)
        fam_w: dict[str, float] = defaultdict(float)
        for r in s_err:
            for ew in r.get("error_family_weights", []):
                fam_w[ew["label"]] += ew["weight"]

        values = [fam_w.get(f, 0) / n_all * 100 for f in fams]
        values += values[:1]

        ax.plot(angles, values, 'o-', linewidth=2, label=f"{strat_label(s)} (n={n_all})",
                color=colors[i], markersize=4)
        ax.fill(angles, values, alpha=0.05, color=colors[i])

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(fams, fontsize=9)
    ax.set_title(f"{dataset.upper()} — 策略\"偏科\"分析\n(各维=该错误类型的发生率%)", pad=25, fontsize=13)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.1), fontsize=9)

    fig.tight_layout()
    out = OUTPUT_DIR / f"S9_strategy_radar_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart S10: 策略切换净效应 — 按错误类型分解 ───────────────────────
def plot_s10_net_effect_by_error_type(dataset: str, error_recs: list[dict], all_recs: list[dict]) -> Path:
    """按错误类型分解策略切换的净效应：每种错误类型分别有多少被修复/新增。"""
    ds_err = [r for r in error_recs if r["dataset"] == dataset]
    ds_all = [r for r in all_recs if r["dataset"] == dataset]

    err_lookup = {}
    for r in ds_err:
        err_lookup[(r["model"], r["sample_id"], r["strategy"])] = r
    all_lookup = {}
    for r in ds_all:
        all_lookup[(r["model"], r["sample_id"], r["strategy"])] = r

    targets = [s for s in ["agent_heuristic", "workflow", "self_correction"]
               if any(r["strategy"] == s for r in ds_all)]
    if not targets:
        return Path()

    fams = ERROR_FAMILY_ORDER

    fig, axes = plt.subplots(1, len(targets), figsize=(7 * len(targets), 8), sharey=True)
    if len(targets) == 1:
        axes = [axes]

    for idx, target in enumerate(targets):
        ax = axes[idx]
        fixed_by_fam: dict[str, int] = defaultdict(int)
        degraded_by_fam: dict[str, int] = defaultdict(int)

        direct_pairs = set()
        for (m, sid, s) in all_lookup:
            if s == "baseline_direct":
                if (m, sid, target) in all_lookup:
                    direct_pairs.add((m, sid))

        for m, sid in direct_pairs:
            d_err = err_lookup.get((m, sid, "baseline_direct"))
            t_err = err_lookup.get((m, sid, target))

            if d_err and not t_err:
                # Fixed
                fixed_by_fam[d_err["primary_error_family"]] += 1
            elif not d_err and t_err:
                # Degraded
                degraded_by_fam[t_err["primary_error_family"]] += 1

        y = np.arange(len(fams))
        fix_vals = [fixed_by_fam.get(f, 0) for f in fams]
        deg_vals = [-degraded_by_fam.get(f, 0) for f in fams]
        net_vals = [fix_vals[i] + deg_vals[i] for i in range(len(fams))]

        ax.barh(y - 0.2, fix_vals, height=0.35, color="#27ae60", label="修复", alpha=0.85)
        ax.barh(y + 0.2, deg_vals, height=0.35, color="#e74c3c", label="恶化", alpha=0.85)
        # Net markers
        for i, nv in enumerate(net_vals):
            color = "#27ae60" if nv > 0 else "#e74c3c"
            ax.plot(nv, i, 'D', color=color, markersize=8, zorder=5)
            ax.text(nv + (2 if nv >= 0 else -2), i,
                    f"净{nv:+d}", va="center", ha="left" if nv >= 0 else "right",
                    fontsize=8, fontweight="bold", color=color)

        ax.set_yticks(y)
        if idx == 0:
            ax.set_yticklabels(fams, fontsize=10)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("样本数")

        total_fix = sum(fix_vals)
        total_deg = sum(-d for d in deg_vals)
        ax.set_title(f"Direct → {strat_label(target)}\n修复{total_fix} / 恶化{total_deg} / 净{total_fix - total_deg:+d}",
                     fontsize=11)
        ax.legend(fontsize=8)

    fig.suptitle(f"{dataset.upper()} — 策略切换净效应 (按错误类型分解)", fontsize=13, y=1.02)
    fig.tight_layout()
    out = OUTPUT_DIR / f"S10_net_effect_by_error_type_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart S11: 策略在各模型上的错误率分散度 ──────────────────────────
def plot_s11_strategy_model_interaction(dataset: str, error_recs: list[dict], all_recs: list[dict]) -> Path:
    """热力图: 行=策略, 列=模型, 值=错误率。展示策略×模型的交互效应。"""
    ds_err = [r for r in error_recs if r["dataset"] == dataset]
    ds_all = [r for r in all_recs if r["dataset"] == dataset]

    strats = ordered_strategies({r["strategy"] for r in ds_all})
    models = sorted({r["model"] for r in ds_all})

    MODEL_LABELS = {
        "gemini-2.0-flash-lite": "Gem2.0FL",
        "gemini-2.5-flash-lite": "Gem2.5FL",
        "gemini-3.1-flash-lite-preview": "Gem3.1FL",
        "gemini-3-flash-preview": "Gem3Flash",
        "gemini-3.1-pro-preview": "Gem3.1Pro",
        "LongCat-Flash-Lite": "LongCat",
        "deepseek-chat": "DSV3",
        "gemini-2.0-flash": "Gem2.0F",
    }

    if len(strats) < 2 or len(models) < 2:
        return Path()

    matrix = np.full((len(strats), len(models)), np.nan)
    for i, s in enumerate(strats):
        for j, m in enumerate(models):
            n_err = sum(1 for r in ds_err if r["strategy"] == s and r["model"] == m)
            n_all = sum(1 for r in ds_all if r["strategy"] == s and r["model"] == m)
            if n_all > 5:
                matrix[i, j] = n_err / n_all * 100

    fig, ax = plt.subplots(figsize=(max(10, len(models) * 1.5), max(5, len(strats) * 0.8)))
    im = ax.imshow(matrix, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=100)

    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([MODEL_LABELS.get(m, m[:12]) for m in models], rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(len(strats)))
    ax.set_yticklabels([strat_label(s) for s in strats], fontsize=10)

    for i in range(len(strats)):
        for j in range(len(models)):
            val = matrix[i, j]
            if not np.isnan(val):
                ax.text(j, i, f"{val:.0f}%", ha="center", va="center",
                        fontsize=8, color="white" if val > 55 else "black")

    plt.colorbar(im, ax=ax, label="错误率 (%)")
    ax.set_title(f"{dataset.upper()} — 策略×模型 错误率热力图", fontsize=13)

    fig.tight_layout()
    out = OUTPUT_DIR / f"S11_strategy_model_heatmap_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Textual Summary ──────────────────────────────────────────────────
def generate_strategy_summary(dataset: str, error_recs: list[dict], all_recs: list[dict]) -> str:
    ds_err = [r for r in error_recs if r["dataset"] == dataset]
    ds_all = [r for r in all_recs if r["dataset"] == dataset]

    strats = ordered_strategies({r["strategy"] for r in ds_err})
    lines = [f"\n{'='*60}", f" {dataset.upper()} 策略×错误类型分析", f"{'='*60}"]

    lines.append(f"\n--- 各策略错误率 ---")
    for s in strats:
        n_err = sum(1 for r in ds_err if r["strategy"] == s)
        n_all = sum(1 for r in ds_all if r["strategy"] == s)
        rate = n_err / n_all * 100 if n_all > 0 else 0
        lines.append(f"  {strat_label(s):12s}: {n_err:5d}/{n_all:5d} = {rate:.1f}%")

    lines.append(f"\n--- 各策略的主导错误类型 TOP3 ---")
    for s in strats:
        s_err = [r for r in ds_err if r["strategy"] == s]
        fam_c = Counter(r["primary_error_family"] for r in s_err)
        top3 = fam_c.most_common(3)
        top3_str = ", ".join(f"{k}({v}/{len(s_err)}={v/len(s_err)*100:.0f}%)" for k, v in top3)
        lines.append(f"  {strat_label(s):12s}: {top3_str}")

    # Transition analysis
    err_lookup = {(r["model"], r["sample_id"], r["strategy"]): r for r in ds_err}
    all_lookup = {(r["model"], r["sample_id"], r["strategy"]): r for r in ds_all}

    for target in ["agent_heuristic", "workflow"]:
        if not any(r["strategy"] == target for r in ds_all):
            continue
        direct_pairs = set()
        for (m, sid, s) in all_lookup:
            if s == "baseline_direct" and (m, sid, target) in all_lookup:
                direct_pairs.add((m, sid))

        fixed = 0
        degraded = 0
        for m, sid in direct_pairs:
            d_err = (m, sid, "baseline_direct") in err_lookup
            t_err = (m, sid, target) in err_lookup
            if d_err and not t_err:
                fixed += 1
            elif not d_err and t_err:
                degraded += 1

        lines.append(f"\n--- Direct → {strat_label(target)} (n={len(direct_pairs)}) ---")
        lines.append(f"  修复: {fixed} ({fixed/len(direct_pairs)*100:.1f}%)")
        lines.append(f"  恶化: {degraded} ({degraded/len(direct_pairs)*100:.1f}%)")
        lines.append(f"  净效应: {fixed - degraded:+d} ({(fixed-degraded)/len(direct_pairs)*100:+.1f}%)")

    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────────
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {OUTPUT_DIR}")

    error_recs = load_error_records()
    all_recs = load_latest_records()
    print(f"错误记录: {len(error_recs)}, 全量记录: {len(all_recs)}")

    all_summaries = []

    for ds in DATASETS:
        ds_err = [r for r in error_recs if r["dataset"] == ds]
        if not ds_err:
            print(f"[{ds}] 跳过: 无错误记录")
            continue

        print(f"\n{'='*50}")
        print(f" 生成 {ds.upper()} 策略错误分析图表 ...")
        print(f"{'='*50}")

        chart_funcs = [
            ("S1_error_profile", lambda d=ds: plot_s1_strategy_error_profile(d, error_recs, all_recs)),
            ("S2_diff_vs_direct", lambda d=ds: plot_s2_strategy_diff_vs_direct(d, error_recs, all_recs)),
            ("S3_difficulty_heatmap", lambda d=ds: plot_s3_strategy_difficulty_heatmap(d, error_recs, all_recs)),
            ("S4_error_by_difficulty", lambda d=ds: plot_s4_strategy_error_by_difficulty(d, error_recs, all_recs)),
            ("S5_error_transition", lambda d=ds: plot_s5_error_transition_matrix(d, error_recs, all_recs)),
            ("S6_fix_degrade_rate", lambda d=ds: plot_s6_strategy_fix_degrade_rate(d, error_recs, all_recs)),
            ("S7_unique_fix", lambda d=ds: plot_s7_unique_fix(d, error_recs, all_recs)),
            ("S8_mechanism_profile", lambda d=ds: plot_s8_strategy_mechanism_profile(d, error_recs, all_recs)),
            ("S9_radar", lambda d=ds: plot_s9_strategy_specialization_radar(d, error_recs, all_recs)),
            ("S10_net_effect", lambda d=ds: plot_s10_net_effect_by_error_type(d, error_recs, all_recs)),
            ("S11_model_heatmap", lambda d=ds: plot_s11_strategy_model_interaction(d, error_recs, all_recs)),
        ]

        for name, func in chart_funcs:
            try:
                out = func()
                if out and out.exists():
                    print(f"  ✓ {name} → {out.name}")
                else:
                    print(f"  - {name} (无数据/跳过)")
            except Exception as e:
                import traceback
                print(f"  ✗ {name}: {e}")
                traceback.print_exc()

        summary = generate_strategy_summary(ds, error_recs, all_recs)
        all_summaries.append(summary)
        print(summary)

    if all_summaries:
        summary_path = OUTPUT_DIR / "strategy_analysis_summary.txt"
        summary_path.write_text("\n".join(all_summaries), encoding="utf-8")
        print(f"\n综合摘要已写入: {summary_path}")

    print(f"\n全部完成。输出目录: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
