"""深度样本级错误分析：从每个样本的具体错误情况入手，按多维度切片分析错误概率与因素的关系。

数据来源:
  - report/reflection_analysis/sample_error_rate_ranked_*.json (按错误类型堆叠)
  - report/reflection_analysis/sample_error_rate_ranked_by_mechanism_*.json (按机制堆叠)
  - report/reflection_analysis/sample_error_rate_ranked_by_model_*.json (按模型堆叠)
  - report/reflection_analysis/sample_error_rate_ranked_by_strategy_*.json (按策略堆叠)
  - report/reflection_analysis/error_analysis_records.jsonl (原始错误记录)
  - report/latest_sample_records.jsonl (全量记录含成功)

输出到: report/charts/deep_sample_analysis/
"""

from __future__ import annotations

import json
import math
import textwrap
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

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

# ── Paths ─────────────────────────────────────────────────────────────
PROJECT = Path(__file__).resolve().parents[2]
ANALYSIS_DIR = PROJECT / "report" / "reflection_analysis"
LATEST_RECORDS = PROJECT / "report" / "latest_sample_records.jsonl"
ERROR_RECORDS = ANALYSIS_DIR / "error_analysis_records.jsonl"
OUTPUT_DIR = PROJECT / "report" / "charts" / "deep_sample_analysis"

DATASETS = ["spider", "bird", "cosql"]
DIFFICULTY_ORDER_SPIDER = ["easy", "medium", "hard", "extra"]
DIFFICULTY_ORDER_BIRD = ["simple", "moderate", "challenging"]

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
RATE_BANDS = [
    ("100%", lambda r: r == 1.0),
    ("70-99%", lambda r: 0.7 <= r < 1.0),
    ("50-69%", lambda r: 0.5 <= r < 0.7),
    ("30-49%", lambda r: 0.3 <= r < 0.5),
    ("1-29%", lambda r: 0.0 < r < 0.3),
]
BAND_COLORS = {"100%": "#c0392b", "70-99%": "#e74c3c", "50-69%": "#f39c12", "30-49%": "#27ae60", "1-29%": "#2980b9"}

STRATEGY_LABELS = {
    "baseline_direct": "Direct", "workflow": "Workflow", "agent_heuristic": "Agent",
    "baseline_fewshot": "Few-shot", "baseline_fewshot_pro": "Few-shot+",
    "self_correction": "Self-Corr", "agent_multi_role": "Multi-Role",
    "framework_vanna": "Vanna", "baseline_cot": "CoT",
}
MODEL_LABELS = {
    "gemini-2.0-flash-lite": "Gemini 2.0 FL",
    "gemini-2.5-flash-lite": "Gemini 2.5 FL",
    "gemini-3.1-flash-lite-preview": "Gemini 3.1 FL",
    "gemini-3-flash-preview": "Gemini 3 Flash",
    "gemini-3.1-pro-preview": "Gemini 3.1 Pro",
    "LongCat-Flash-Lite": "LongCat FL",
    "deepseek-chat": "DeepSeek V3",
    "gemini-2.0-flash": "Gemini 2.0 Flash",
}


# ── Data Loading ──────────────────────────────────────────────────────
def load_ranked_json(dataset: str, suffix: str = "") -> list[dict]:
    """Load sample_error_rate_ranked[_suffix]_dataset.json"""
    name = f"sample_error_rate_ranked{suffix}_{dataset}.json"
    path = ANALYSIS_DIR / name
    if not path.exists():
        return []
    return json.loads(path.read_text("utf-8"))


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


def difficulty_order(dataset: str) -> list[str]:
    if dataset == "bird":
        return DIFFICULTY_ORDER_BIRD
    return DIFFICULTY_ORDER_SPIDER


def band_of(rate: float) -> str:
    for name, pred in RATE_BANDS:
        if pred(rate):
            return name
    return "0%"


# ── Chart 1: 错误率CDF (按难度分面) ──────────────────────────────────
def plot_error_rate_cdf(dataset: str) -> Path:
    """每个难度画一条CDF曲线，显示多少比例的样本在某个错误率阈值以下。"""
    rows = load_ranked_json(dataset)
    if not rows:
        return Path()
    
    diffs = difficulty_order(dataset)
    slices = {d: [] for d in diffs}
    for r in rows:
        d = r.get("difficulty", "unknown")
        if d in slices:
            slices[d].append(r["error_rate"])
    
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.RdYlGn_r(np.linspace(0.15, 0.85, len(diffs)))
    
    for i, d in enumerate(diffs):
        rates = sorted(slices[d])
        if not rates:
            continue
        n = len(rates)
        y = np.arange(1, n + 1) / n
        ax.step(rates, y, where="post", label=f"{d} (n={n})", color=colors[i], linewidth=2)
    
    ax.set_xlabel("样本错误率 (跨所有模型×策略)")
    ax.set_ylabel("累积比例")
    ax.set_title(f"{dataset.upper()} — 样本错误率CDF (按难度)")
    ax.legend()
    ax.set_xlim(0, 1.05)
    ax.set_ylim(0, 1.05)
    ax.axvline(0.5, color="gray", linestyle="--", alpha=0.3)
    ax.axvline(1.0, color="gray", linestyle="--", alpha=0.3)
    ax.grid(True, alpha=0.2)
    
    out = OUTPUT_DIR / f"1_cdf_{dataset}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


# ── Chart 2: 错误率直方图 (按难度分面) ────────────────────────────────
def plot_error_rate_histogram(dataset: str) -> Path:
    """按难度分面，每个面板是一个错误率分布直方图。"""
    rows = load_ranked_json(dataset)
    if not rows:
        return Path()
    
    diffs = difficulty_order(dataset)
    slices = {d: [] for d in diffs}
    for r in rows:
        d = r.get("difficulty", "unknown")
        if d in slices:
            slices[d].append(r["error_rate"])
    
    ncols = len(diffs)
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 5), sharey=True)
    if ncols == 1:
        axes = [axes]
    
    bins = np.linspace(0, 1.02, 21)
    colors_map = plt.cm.RdYlGn_r(np.linspace(0.15, 0.85, len(diffs)))
    
    for i, d in enumerate(diffs):
        ax = axes[i]
        rates = slices[d]
        if rates:
            ax.hist(rates, bins=bins, color=colors_map[i], edgecolor="white", alpha=0.85)
            mean_r = np.mean(rates)
            median_r = np.median(rates)
            pct100 = sum(1 for r in rates if r == 1.0) / len(rates) * 100
            ax.axvline(mean_r, color="red", linestyle="--", linewidth=1.5, label=f"均值 {mean_r:.1%}")
            ax.axvline(median_r, color="blue", linestyle="-.", linewidth=1.5, label=f"中位数 {median_r:.1%}")
            ax.set_title(f"{d} (n={len(rates)})\n全错占比={pct100:.0f}%")
            ax.legend(fontsize=8)
        else:
            ax.set_title(f"{d} (n=0)")
        ax.set_xlabel("错误率")
        if i == 0:
            ax.set_ylabel("样本数")
    
    fig.suptitle(f"{dataset.upper()} — 样本错误率分布直方图 (按难度)", fontsize=14, y=1.02)
    fig.tight_layout()
    out = OUTPUT_DIR / f"2_histogram_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart 3: 按错误率区间的错误类型构成 ───────────────────────────────
def plot_error_type_by_rate_band(dataset: str) -> Path:
    """将样本按错误率区间分组，看每个区间内的dominant错误类型占比。"""
    rows = load_ranked_json(dataset)
    if not rows:
        return Path()
    
    # Aggregate weighted error types per band
    band_weights: dict[str, dict[str, float]] = {b: defaultdict(float) for b, _ in RATE_BANDS}
    band_counts: dict[str, int] = {b: 0 for b, _ in RATE_BANDS}
    
    for r in rows:
        b = band_of(r["error_rate"])
        if b == "0%":
            continue
        band_counts[b] += 1
        stacks = r.get("stack_error_rates", {})
        for label, w in stacks.items():
            band_weights[b][label] += w
    
    # Normalize to percentage
    bands_with_data = [(b, band_weights[b], band_counts[b]) for b, _ in RATE_BANDS if band_counts[b] > 0]
    if not bands_with_data:
        return Path()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(bands_with_data))
    width = 0.65
    
    bottoms = np.zeros(len(bands_with_data))
    for fam in ERROR_FAMILY_ORDER:
        vals = []
        for _, wmap, cnt in bands_with_data:
            total = sum(wmap.values())
            vals.append(wmap.get(fam, 0) / total * 100 if total > 0 else 0)
        vals = np.array(vals)
        ax.bar(x, vals, width, bottom=bottoms, label=fam, color=ERROR_FAMILY_COLORS.get(fam, "#888"))
        bottoms += vals
    
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={c})" for b, _, c in bands_with_data])
    ax.set_ylabel("错误类型占比 (%)")
    ax.set_title(f"{dataset.upper()} — 不同错误率区间的错误类型构成")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax.set_ylim(0, 105)
    
    fig.tight_layout()
    out = OUTPUT_DIR / f"3_error_type_by_rate_band_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart 4: 按错误率区间的机制构成 ───────────────────────────────────
def plot_mechanism_by_rate_band(dataset: str) -> Path:
    """同上，但按高层机制(reasoning_failure等)堆叠。"""
    rows = load_ranked_json(dataset, "_by_mechanism")
    if not rows:
        return Path()
    
    band_weights: dict[str, dict[str, float]] = {b: defaultdict(float) for b, _ in RATE_BANDS}
    band_counts: dict[str, int] = {b: 0 for b, _ in RATE_BANDS}
    
    for r in rows:
        b = band_of(r["error_rate"])
        if b == "0%":
            continue
        band_counts[b] += 1
        for label, w in r.get("stack_error_rates", {}).items():
            band_weights[b][label] += w
    
    bands_with_data = [(b, band_weights[b], band_counts[b]) for b, _ in RATE_BANDS if band_counts[b] > 0]
    if not bands_with_data:
        return Path()
    
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(bands_with_data))
    width = 0.65
    bottoms = np.zeros(len(bands_with_data))
    
    for mech in MECHANISM_ORDER:
        vals = []
        for _, wmap, cnt in bands_with_data:
            total = sum(wmap.values())
            vals.append(wmap.get(mech, 0) / total * 100 if total > 0 else 0)
        vals = np.array(vals)
        ax.bar(x, vals, width, bottom=bottoms,
               label=MECHANISM_LABELS.get(mech, mech), color=MECHANISM_COLORS.get(mech, "#888"))
        bottoms += vals
    
    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={c})" for b, _, c in bands_with_data])
    ax.set_ylabel("机制占比 (%)")
    ax.set_title(f"{dataset.upper()} — 不同错误率区间的高层机制构成")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=9)
    ax.set_ylim(0, 105)
    
    fig.tight_layout()
    out = OUTPUT_DIR / f"4_mechanism_by_rate_band_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart 5: 按难度——错误类型偏向雷达图 ───────────────────────────────
def plot_error_type_radar_by_difficulty(dataset: str) -> Path:
    """每个难度一条雷达线，显示该难度样本的dominant错误类型构成比例。"""
    rows = load_ranked_json(dataset)
    if not rows:
        return Path()
    
    diffs = difficulty_order(dataset)
    diff_weights: dict[str, dict[str, float]] = {d: defaultdict(float) for d in diffs}
    diff_counts: dict[str, int] = {d: 0 for d in diffs}
    
    for r in rows:
        d = r.get("difficulty", "unknown")
        if d not in diff_weights:
            continue
        diff_counts[d] += 1
        for label, w in r.get("stack_error_rates", {}).items():
            diff_weights[d][label] += w
    
    categories = ERROR_FAMILY_ORDER
    N = len(categories)
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(9, 9), subplot_kw=dict(polar=True))
    colors_map = plt.cm.RdYlGn_r(np.linspace(0.15, 0.85, len(diffs)))
    
    for i, d in enumerate(diffs):
        total = sum(diff_weights[d].values())
        if total == 0:
            continue
        values = [diff_weights[d].get(c, 0) / total * 100 for c in categories]
        values += values[:1]
        ax.plot(angles, values, 'o-', linewidth=2, label=f"{d} (n={diff_counts[d]})", color=colors_map[i])
        ax.fill(angles, values, alpha=0.1, color=colors_map[i])
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories, fontsize=9)
    ax.set_title(f"{dataset.upper()} — 不同难度的错误类型偏向", pad=20, fontsize=14)
    ax.legend(loc="upper right", bbox_to_anchor=(1.3, 1.1))
    
    out = OUTPUT_DIR / f"5_radar_error_type_by_difficulty_{dataset}.png"
    fig.tight_layout()
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart 6: 100%错误样本 (hard nuts) 的错误类型饼图 ──────────────────
def plot_hard_nut_profile(dataset: str) -> Path:
    """对100%错误率的样本，排列其dominant错误类型组成。"""
    rows = load_ranked_json(dataset)
    if not rows:
        return Path()
    
    hard_nuts = [r for r in rows if r["error_rate"] == 1.0]
    if not hard_nuts:
        return Path()
    
    # Count dominant error for each hard nut
    dominant_counter: Counter = Counter()
    for r in hard_nuts:
        stacks = r.get("stack_error_rates", {})
        if stacks:
            dominant = max(stacks, key=stacks.get)
            dominant_counter[dominant] += 1
    
    # Also get mechanism breakdown
    mech_rows = load_ranked_json(dataset, "_by_mechanism")
    hard_nut_ids = {r["sample_id"] for r in hard_nuts}
    mech_counter: Counter = Counter()
    for r in mech_rows:
        if r["sample_id"] in hard_nut_ids and r["error_rate"] == 1.0:
            stacks = r.get("stack_error_rates", {})
            if stacks:
                dominant = max(stacks, key=stacks.get)
                mech_counter[dominant] += 1
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 7))
    
    # Error type pie
    labels1 = list(dominant_counter.keys())
    sizes1 = list(dominant_counter.values())
    colors1 = [ERROR_FAMILY_COLORS.get(l, "#888") for l in labels1]
    wedges1, texts1, autotexts1 = ax1.pie(
        sizes1, labels=labels1, colors=colors1, autopct=lambda p: f'{p:.0f}%' if p > 3 else '',
        startangle=90, textprops={'fontsize': 9}
    )
    ax1.set_title(f"100%错误样本 (n={len(hard_nuts)})\n主导错误类型", fontsize=12)
    
    # Mechanism pie
    labels2 = [MECHANISM_LABELS.get(k, k) for k in mech_counter.keys()]
    sizes2 = list(mech_counter.values())
    colors2 = [MECHANISM_COLORS.get(k, "#888") for k in mech_counter.keys()]
    if sizes2:
        wedges2, texts2, autotexts2 = ax2.pie(
            sizes2, labels=labels2, colors=colors2, autopct=lambda p: f'{p:.0f}%' if p > 3 else '',
            startangle=90, textprops={'fontsize': 9}
        )
    ax2.set_title(f"100%错误样本 (n={len(hard_nuts)})\n主导归因机制", fontsize=12)
    
    fig.suptitle(f"{dataset.upper()} — \"硬骨头\"样本错误画像", fontsize=14, y=1.02)
    fig.tight_layout()
    out = OUTPUT_DIR / f"6_hard_nut_profile_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart 7: 策略边际效应 (按难度分面) ────────────────────────────────
def plot_strategy_marginal_by_difficulty(dataset: str) -> Path:
    """每个样本在不同策略上的错误率分解 → 按难度分面，展示策略对错误率的边际贡献。"""
    rows = load_ranked_json(dataset, "_by_strategy")
    if not rows:
        return Path()
    
    diffs = difficulty_order(dataset)
    strategies = sorted({s for r in rows for s in r.get("stack_error_rates", {}).keys()})
    
    # For each difficulty, compute the average contribution of each strategy
    diff_strat_avg: dict[str, dict[str, float]] = {}
    diff_counts: dict[str, int] = {}
    
    for d in diffs:
        slice_rows = [r for r in rows if r.get("difficulty") == d]
        if not slice_rows:
            continue
        diff_counts[d] = len(slice_rows)
        strat_sums: dict[str, float] = defaultdict(float)
        for r in slice_rows:
            for s, w in r.get("stack_error_rates", {}).items():
                strat_sums[s] += w
        diff_strat_avg[d] = {s: strat_sums[s] / len(slice_rows) for s in strat_sums}
    
    if not diff_strat_avg:
        return Path()
    
    active_diffs = [d for d in diffs if d in diff_strat_avg]
    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(active_diffs))
    n_strats = len(strategies)
    width = 0.8 / max(n_strats, 1)
    
    strat_colors = plt.cm.Set2(np.linspace(0, 1, n_strats))
    for i, s in enumerate(strategies):
        vals = [diff_strat_avg.get(d, {}).get(s, 0) * 100 for d in active_diffs]
        label = STRATEGY_LABELS.get(s, s)
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=label, color=strat_colors[i])
    
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}\n(n={diff_counts.get(d, 0)})" for d in active_diffs])
    ax.set_ylabel("平均错误贡献率 (%)")
    ax.set_title(f"{dataset.upper()} — 各策略在不同难度上的平均错误贡献")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    
    fig.tight_layout()
    out = OUTPUT_DIR / f"7_strategy_marginal_by_difficulty_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart 8: 模型边际效应 (按难度分面) ────────────────────────────────
def plot_model_marginal_by_difficulty(dataset: str) -> Path:
    """每个难度下各模型的平均错误贡献。"""
    rows = load_ranked_json(dataset, "_by_model")
    if not rows:
        return Path()
    
    diffs = difficulty_order(dataset)
    models = sorted({m for r in rows for m in r.get("stack_error_rates", {}).keys()})
    
    diff_model_avg: dict[str, dict[str, float]] = {}
    diff_counts: dict[str, int] = {}
    
    for d in diffs:
        slice_rows = [r for r in rows if r.get("difficulty") == d]
        if not slice_rows:
            continue
        diff_counts[d] = len(slice_rows)
        model_sums: dict[str, float] = defaultdict(float)
        for r in slice_rows:
            for m, w in r.get("stack_error_rates", {}).items():
                model_sums[m] += w
        diff_model_avg[d] = {m: model_sums[m] / len(slice_rows) for m in model_sums}
    
    if not diff_model_avg:
        return Path()
    
    active_diffs = [d for d in diffs if d in diff_model_avg]
    fig, ax = plt.subplots(figsize=(14, 6))
    x = np.arange(len(active_diffs))
    n_models = len(models)
    width = 0.8 / max(n_models, 1)
    
    model_colors = plt.cm.tab10(np.linspace(0, 1, n_models))
    for i, m in enumerate(models):
        vals = [diff_model_avg.get(d, {}).get(m, 0) * 100 for d in active_diffs]
        label = MODEL_LABELS.get(m, m)
        ax.bar(x + i * width - 0.4 + width / 2, vals, width, label=label, color=model_colors[i])
    
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}\n(n={diff_counts.get(d, 0)})" for d in active_diffs])
    ax.set_ylabel("平均错误贡献率 (%)")
    ax.set_title(f"{dataset.upper()} — 各模型在不同难度上的平均错误贡献")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    
    fig.tight_layout()
    out = OUTPUT_DIR / f"8_model_marginal_by_difficulty_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart 9: 难度×错误类型联合热力图 (每个样本维度) ─────────────────
def plot_difficulty_error_type_heatmap(dataset: str) -> Path:
    """行=难度，列=错误类型，值=该难度下具有该dominant错误类型的样本占比。"""
    rows = load_ranked_json(dataset)
    if not rows:
        return Path()
    
    diffs = difficulty_order(dataset)
    
    # For each sample, find its dominant error type
    diff_dominant: dict[str, Counter] = {d: Counter() for d in diffs}
    diff_total: dict[str, int] = {d: 0 for d in diffs}
    
    for r in rows:
        d = r.get("difficulty", "unknown")
        if d not in diff_dominant:
            continue
        diff_total[d] += 1
        stacks = r.get("stack_error_rates", {})
        if stacks:
            dominant = max(stacks, key=stacks.get)
            diff_dominant[d][dominant] += 1
    
    active_diffs = [d for d in diffs if diff_total[d] > 0]
    fams = ERROR_FAMILY_ORDER
    
    matrix = np.zeros((len(active_diffs), len(fams)))
    for i, d in enumerate(active_diffs):
        total = diff_total[d]
        for j, f in enumerate(fams):
            matrix[i, j] = diff_dominant[d].get(f, 0) / total * 100 if total > 0 else 0
    
    fig, ax = plt.subplots(figsize=(14, 5))
    im = ax.imshow(matrix, cmap="YlOrRd", aspect="auto")
    
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels(fams, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(len(active_diffs)))
    ax.set_yticklabels([f"{d} (n={diff_total[d]})" for d in active_diffs], fontsize=11)
    
    for i in range(len(active_diffs)):
        for j in range(len(fams)):
            val = matrix[i, j]
            if val > 0:
                ax.text(j, i, f"{val:.1f}%", ha="center", va="center",
                       fontsize=9, color="white" if val > 20 else "black")
    
    plt.colorbar(im, ax=ax, label="样本占比 (%)")
    ax.set_title(f"{dataset.upper()} — 难度×主导错误类型 样本分布热力图", fontsize=13)
    
    fig.tight_layout()
    out = OUTPUT_DIR / f"9_difficulty_error_heatmap_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart 10: 错误率区间内的策略/模型偏向 (蝴蝶图) ───────────────────
def plot_factor_butterfly_by_rate_band(dataset: str, factor: str) -> Path:
    """对每个错误率区间，比较各因子(策略/模型)的平均贡献 vs 整体平均，显示偏差。"""
    suffix = "_by_strategy" if factor == "strategy" else "_by_model"
    rows = load_ranked_json(dataset, suffix)
    if not rows:
        return Path()
    
    label_map = STRATEGY_LABELS if factor == "strategy" else MODEL_LABELS
    
    # Global average contribution of each factor across all samples
    all_factors = sorted({f for r in rows for f in r.get("stack_error_rates", {}).keys()})
    global_sums: dict[str, float] = defaultdict(float)
    global_n = len(rows)
    
    for r in rows:
        for f, w in r.get("stack_error_rates", {}).items():
            global_sums[f] += w
    
    global_avg = {f: global_sums[f] / global_n for f in all_factors}
    
    # Per-band average
    band_data: dict[str, dict[str, float]] = {}
    band_counts: dict[str, int] = {}
    
    for bname, bpred in RATE_BANDS:
        band_rows = [r for r in rows if bpred(r["error_rate"])]
        if not band_rows:
            continue
        band_counts[bname] = len(band_rows)
        fsums: dict[str, float] = defaultdict(float)
        for r in band_rows:
            for f, w in r.get("stack_error_rates", {}).items():
                fsums[f] += w
        band_data[bname] = {f: fsums[f] / len(band_rows) for f in fsums}
    
    if not band_data:
        return Path()
    
    active_bands = [b for b, _ in RATE_BANDS if b in band_data]
    
    fig, axes = plt.subplots(1, len(active_bands), figsize=(5 * len(active_bands), 6), sharey=True)
    if len(active_bands) == 1:
        axes = [axes]
    
    for idx, bname in enumerate(active_bands):
        ax = axes[idx]
        deviations = {}
        for f in all_factors:
            band_avg = band_data[bname].get(f, 0)
            dev = (band_avg - global_avg.get(f, 0)) * 100  # in pp
            deviations[f] = dev
        
        sorted_factors = sorted(all_factors, key=lambda f: deviations.get(f, 0))
        y = np.arange(len(sorted_factors))
        vals = [deviations[f] for f in sorted_factors]
        colors = ["#e74c3c" if v > 0 else "#27ae60" for v in vals]
        labels = [label_map.get(f, f) for f in sorted_factors]
        
        ax.barh(y, vals, color=colors, height=0.6)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=9)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_xlabel("偏差 (pp vs 全局平均)")
        ax.set_title(f"{bname} (n={band_counts[bname]})")
    
    factor_label = "策略" if factor == "strategy" else "模型"
    fig.suptitle(f"{dataset.upper()} — 各错误率区间的{factor_label}贡献偏差 (vs 全局)", fontsize=13)
    fig.tight_layout()
    out = OUTPUT_DIR / f"10_{factor}_deviation_by_band_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart 11: 难度×机制联合分析 (堆叠面积图) ─────────────────────────
def plot_mechanism_by_difficulty_stacked(dataset: str) -> Path:
    """按难度展示高层机制的加权占比变化趋势。"""
    rows = load_ranked_json(dataset, "_by_mechanism")
    if not rows:
        return Path()
    
    diffs = difficulty_order(dataset)
    diff_weights: dict[str, dict[str, float]] = {d: defaultdict(float) for d in diffs}
    diff_counts: dict[str, int] = {d: 0 for d in diffs}
    
    for r in rows:
        d = r.get("difficulty", "unknown")
        if d not in diff_weights:
            continue
        diff_counts[d] += 1
        for label, w in r.get("stack_error_rates", {}).items():
            diff_weights[d][label] += w
    
    active_diffs = [d for d in diffs if diff_counts[d] > 0]
    if not active_diffs:
        return Path()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    x = np.arange(len(active_diffs))
    bottoms = np.zeros(len(active_diffs))
    
    for mech in MECHANISM_ORDER:
        vals = []
        for d in active_diffs:
            total = sum(diff_weights[d].values())
            vals.append(diff_weights[d].get(mech, 0) / total * 100 if total > 0 else 0)
        vals = np.array(vals)
        ax.bar(x, vals, bottom=bottoms, label=MECHANISM_LABELS.get(mech, mech),
               color=MECHANISM_COLORS.get(mech, "#888"), width=0.6)
        # Add percentage text
        for i, v in enumerate(vals):
            if v > 4:
                ax.text(i, bottoms[i] + v / 2, f"{v:.1f}%", ha="center", va="center", fontsize=9)
        bottoms += vals
    
    ax.set_xticks(x)
    ax.set_xticklabels([f"{d}\n(n={diff_counts[d]})" for d in active_diffs])
    ax.set_ylabel("机制占比 (%)")
    ax.set_title(f"{dataset.upper()} — 不同难度的高层归因机制构成")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1))
    ax.set_ylim(0, 105)
    
    fig.tight_layout()
    out = OUTPUT_DIR / f"11_mechanism_by_difficulty_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart 12: 样本"易变性"分析 ───────────────────────────────────────
def plot_sample_volatility(dataset: str) -> Path:
    """比较样本错误率的分散程度: 按难度分组的箱线图。
    同时标注"一致性高"(0%或100%)和"配置敏感"(30-70%)的样本比例。
    """
    rows = load_ranked_json(dataset)
    if not rows:
        return Path()
    
    diffs = difficulty_order(dataset)
    slices = {d: [] for d in diffs}
    for r in rows:
        d = r.get("difficulty", "unknown")
        if d in slices:
            slices[d].append(r["error_rate"])
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    data_for_box = []
    labels = []
    for d in diffs:
        if slices[d]:
            data_for_box.append(slices[d])
            total = len(slices[d])
            pct_always_wrong = sum(1 for r in slices[d] if r == 1.0) / total * 100
            pct_sensitive = sum(1 for r in slices[d] if 0.3 <= r <= 0.7) / total * 100
            labels.append(f"{d}\n(n={total})\n全错:{pct_always_wrong:.0f}%\n敏感:{pct_sensitive:.0f}%")
    
    if not data_for_box:
        plt.close(fig)
        return Path()
    
    bp = ax.boxplot(data_for_box, labels=labels, patch_artist=True, widths=0.5,
                    showmeans=True, meanprops=dict(marker='D', markerfacecolor='red', markersize=6))
    
    colors = plt.cm.RdYlGn_r(np.linspace(0.15, 0.85, len(data_for_box)))
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.5)
    
    ax.set_ylabel("样本错误率")
    ax.set_title(f"{dataset.upper()} — 样本错误率分布箱线图 (按难度)\n全错=100%错误率占比, 敏感=30-70%错误率占比")
    ax.axhline(0.5, color="gray", linestyle="--", alpha=0.3)
    ax.axhline(1.0, color="red", linestyle="--", alpha=0.3)
    ax.grid(True, alpha=0.2, axis="y")
    
    fig.tight_layout()
    out = OUTPUT_DIR / f"12_volatility_boxplot_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart 13: db_id 相关性分析 ────────────────────────────────────────
def plot_db_error_rate(dataset: str) -> Path:
    """按数据库(db_id)聚合错误率，找出高错误率的数据库。"""
    error_recs = load_error_records()
    latest_recs = load_latest_records()
    
    ds_errors = [r for r in error_recs if r.get("dataset") == dataset]
    ds_all = [r for r in latest_recs if r.get("dataset") == dataset]
    
    if not ds_all:
        return Path()
    
    db_total: Counter = Counter()
    db_errors_cnt: Counter = Counter()
    
    for r in ds_all:
        db = r.get("db_id", "unknown")
        db_total[db] += 1
    
    for r in ds_errors:
        db = r.get("db_id", "unknown")
        db_errors_cnt[db] += 1
    
    # Filter to db_ids with >= 20 attempts
    min_attempts = 20
    db_rates = []
    for db in db_total:
        if db_total[db] >= min_attempts:
            rate = db_errors_cnt[db] / db_total[db]
            db_rates.append((db, rate, db_total[db], db_errors_cnt[db]))
    
    if not db_rates:
        return Path()
    
    db_rates.sort(key=lambda x: -x[1])
    top_n = min(40, len(db_rates))
    db_rates = db_rates[:top_n]
    
    fig, ax = plt.subplots(figsize=(14, max(8, top_n * 0.3)))
    y = np.arange(top_n)
    rates = [r[1] * 100 for r in db_rates]
    labels = [f"{r[0]} ({r[3]}/{r[2]})" for r in db_rates]
    
    colors = ["#e74c3c" if r > 60 else "#f39c12" if r > 40 else "#27ae60" for r in rates]
    ax.barh(y, rates, color=colors, height=0.7)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("错误率 (%)")
    ax.set_title(f"{dataset.upper()} — Top {top_n} 高错误率数据库 (≥{min_attempts}次尝试)")
    ax.axvline(50, color="red", linestyle="--", alpha=0.5)
    
    for i, r in enumerate(rates):
        ax.text(r + 0.5, i, f"{r:.1f}%", va="center", fontsize=8)
    
    fig.tight_layout()
    out = OUTPUT_DIR / f"13_db_error_rate_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart 14: 错误类型共现分析 ────────────────────────────────────────
def plot_error_cooccurrence(dataset: str) -> Path:
    """每个样本可能有多种加权错误类型。分析哪些错误类型经常在同一个样本中共现。"""
    error_recs = load_error_records()
    ds_recs = [r for r in error_recs if r.get("dataset") == dataset]
    
    if not ds_recs:
        return Path()
    
    # Group by sample_id, collect all error families
    sample_families: dict[str, set] = defaultdict(set)
    for r in ds_recs:
        sid = r.get("sample_id", "")
        fam = r.get("primary_error_family", "其他")
        sample_families[sid].add(fam)
    
    # Build co-occurrence matrix
    fams = ERROR_FAMILY_ORDER
    n = len(fams)
    cooc = np.zeros((n, n))
    
    for sid, families in sample_families.items():
        fam_list = [f for f in families if f in fams]
        for i, f1 in enumerate(fams):
            if f1 in fam_list:
                for j, f2 in enumerate(fams):
                    if f2 in fam_list:
                        cooc[i, j] += 1
    
    # Normalize by diagonal (self-occurrence)
    diag = np.diag(cooc).copy()
    diag[diag == 0] = 1
    cooc_pct = cooc / diag[:, None] * 100
    
    fig, ax = plt.subplots(figsize=(10, 9))
    im = ax.imshow(cooc_pct, cmap="Blues", vmin=0, vmax=100)
    
    ax.set_xticks(range(n))
    ax.set_xticklabels(fams, rotation=45, ha="right", fontsize=9)
    ax.set_yticks(range(n))
    ax.set_yticklabels(fams, fontsize=9)
    
    for i in range(n):
        for j in range(n):
            val = cooc_pct[i, j]
            if val > 0:
                ax.text(j, i, f"{val:.0f}%", ha="center", va="center",
                       fontsize=8, color="white" if val > 50 else "black")
    
    plt.colorbar(im, ax=ax, label="条件共现率 (%)")
    ax.set_title(f"{dataset.upper()} — 错误类型共现矩阵\n(行=给定该类型, 列=同时出现该类型的概率)", fontsize=12)
    
    fig.tight_layout()
    out = OUTPUT_DIR / f"14_error_cooccurrence_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart 15: 策略切换改善率 ─────────────────────────────────────────
def plot_strategy_transition_benefit(dataset: str) -> Path:
    """从Direct→Agent和Direct→Workflow的逐样本改善/恶化统计。"""
    latest_recs = load_latest_records()
    ds_recs = [r for r in latest_recs if r.get("dataset") == dataset]
    
    if not ds_recs:
        return Path()
    
    # Build per-model per-sample per-strategy result
    # key: (model, sample_id, strategy) -> execution_match
    results: dict[tuple, bool | None] = {}
    for r in ds_recs:
        key = (r.get("model",""), r.get("sample_id",""), r.get("strategy",""))
        results[key] = r.get("execution_match")
    
    # For each model, compare Direct vs Agent and Direct vs Workflow
    transitions = {"Direct→Agent": {"improved": 0, "worsened": 0, "unchanged_ok": 0, "unchanged_err": 0},
                   "Direct→Workflow": {"improved": 0, "worsened": 0, "unchanged_ok": 0, "unchanged_err": 0}}
    
    all_models = {r.get("model","") for r in ds_recs}
    all_samples = {r.get("sample_id","") for r in ds_recs}
    
    for model in all_models:
        for sample in all_samples:
            direct = results.get((model, sample, "baseline_direct"))
            agent = results.get((model, sample, "agent_heuristic"))
            workflow = results.get((model, sample, "workflow"))
            
            if direct is not None and agent is not None:
                if direct and not agent:
                    transitions["Direct→Agent"]["worsened"] += 1
                elif not direct and agent:
                    transitions["Direct→Agent"]["improved"] += 1
                elif direct and agent:
                    transitions["Direct→Agent"]["unchanged_ok"] += 1
                else:
                    transitions["Direct→Agent"]["unchanged_err"] += 1
            
            if direct is not None and workflow is not None:
                if direct and not workflow:
                    transitions["Direct→Workflow"]["worsened"] += 1
                elif not direct and workflow:
                    transitions["Direct→Workflow"]["improved"] += 1
                elif direct and workflow:
                    transitions["Direct→Workflow"]["unchanged_ok"] += 1
                else:
                    transitions["Direct→Workflow"]["unchanged_err"] += 1
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    for idx, (trans_name, counts) in enumerate(transitions.items()):
        ax = axes[idx]
        total = sum(counts.values())
        if total == 0:
            ax.set_title(f"{trans_name}\n无数据")
            continue
        
        categories = ["改善\n(错→对)", "恶化\n(对→错)", "保持正确", "保持错误"]
        values = [counts["improved"], counts["worsened"], counts["unchanged_ok"], counts["unchanged_err"]]
        pcts = [v / total * 100 for v in values]
        bar_colors = ["#27ae60", "#e74c3c", "#3498db", "#95a5a6"]
        
        bars = ax.bar(categories, pcts, color=bar_colors, width=0.6)
        for bar, pct, val in zip(bars, pcts, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                    f"{pct:.1f}%\n({val})", ha="center", fontsize=9)
        
        net = counts["improved"] - counts["worsened"]
        net_pct = net / total * 100
        ax.set_title(f"{trans_name}\n总配对={total}, 净改善={net_pct:+.1f}%")
        ax.set_ylabel("样本比例 (%)")
    
    fig.suptitle(f"{dataset.upper()} — 策略切换的逐样本改善/恶化分析", fontsize=14)
    fig.tight_layout()
    out = OUTPUT_DIR / f"15_strategy_transition_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Chart 16: 难度转移之间的错误类型变化 (Sankey-like grouped bar) ────
def plot_error_type_shift_by_difficulty(dataset: str) -> Path:
    """展示从简单→复杂，每种错误类型占比如何变化。用折线图而非堆叠柱。"""
    rows = load_ranked_json(dataset)
    if not rows:
        return Path()
    
    diffs = difficulty_order(dataset)
    diff_weights: dict[str, dict[str, float]] = {d: defaultdict(float) for d in diffs}
    diff_total_w: dict[str, float] = {d: 0 for d in diffs}
    
    for r in rows:
        d = r.get("difficulty", "unknown")
        if d not in diff_weights:
            continue
        for label, w in r.get("stack_error_rates", {}).items():
            diff_weights[d][label] += w
            diff_total_w[d] += w
    
    active_diffs = [d for d in diffs if diff_total_w[d] > 0]
    if len(active_diffs) < 2:
        return Path()
    
    fig, ax = plt.subplots(figsize=(10, 7))
    x = np.arange(len(active_diffs))
    
    for fam in ERROR_FAMILY_ORDER:
        vals = []
        for d in active_diffs:
            total = diff_total_w[d]
            vals.append(diff_weights[d].get(fam, 0) / total * 100 if total > 0 else 0)
        ax.plot(x, vals, 'o-', linewidth=2, markersize=8,
                label=fam, color=ERROR_FAMILY_COLORS.get(fam, "#888"))
    
    ax.set_xticks(x)
    ax.set_xticklabels(active_diffs)
    ax.set_xlabel("难度")
    ax.set_ylabel("错误类型占比 (%)")
    ax.set_title(f"{dataset.upper()} — 错误类型占比随难度变化趋势")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax.grid(True, alpha=0.2)
    
    fig.tight_layout()
    out = OUTPUT_DIR / f"16_error_type_trend_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── Textual summary ──────────────────────────────────────────────────
def generate_statistical_summary(dataset: str) -> str:
    """为每个数据集生成统计摘要文本。"""
    rows = load_ranked_json(dataset)
    mech_rows = load_ranked_json(dataset, "_by_mechanism")
    model_rows = load_ranked_json(dataset, "_by_model")
    strat_rows = load_ranked_json(dataset, "_by_strategy")
    
    if not rows:
        return f"\n{dataset.upper()}: 无数据\n"
    
    lines = [f"\n{'='*60}", f" {dataset.upper()} 深度样本分析", f"{'='*60}"]
    
    # Basic stats
    total = len(rows)
    rates = [r["error_rate"] for r in rows]
    lines.append(f"\n样本总数: {total}")
    lines.append(f"错误率范围: {min(rates):.1%} - {max(rates):.1%}")
    lines.append(f"平均错误率: {np.mean(rates):.1%}")
    lines.append(f"中位数错误率: {np.median(rates):.1%}")
    
    # By difficulty
    diffs = difficulty_order(dataset)
    lines.append(f"\n--- 按难度分组 ---")
    for d in diffs:
        d_rows = [r for r in rows if r.get("difficulty") == d]
        if d_rows:
            d_rates = [r["error_rate"] for r in d_rows]
            pct100 = sum(1 for r in d_rates if r == 1.0) / len(d_rates) * 100
            lines.append(f"  {d:12s}: n={len(d_rows):4d}, 均值={np.mean(d_rates):.1%}, "
                        f"中位数={np.median(d_rates):.1%}, 100%={pct100:.0f}%")
    
    # By rate band
    lines.append(f"\n--- 按错误率区间 ---")
    for bname, bpred in RATE_BANDS:
        b_rows = [r for r in rows if bpred(r["error_rate"])]
        if b_rows:
            diffs_in_band = Counter(r.get("difficulty","?") for r in b_rows)
            diff_str = ", ".join(f"{k}:{v}" for k, v in sorted(diffs_in_band.items()))
            lines.append(f"  {bname:8s}: n={len(b_rows):4d} ({diff_str})")
    
    # Dominant error type per difficulty
    lines.append(f"\n--- 各难度主导错误类型 (样本维度) ---")
    for d in diffs:
        d_rows = [r for r in rows if r.get("difficulty") == d]
        if not d_rows:
            continue
        dom_counter: Counter = Counter()
        for r in d_rows:
            stacks = r.get("stack_error_rates", {})
            if stacks:
                dom_counter[max(stacks, key=stacks.get)] += 1
        top3 = dom_counter.most_common(3)
        top3_str = ", ".join(f"{k}({v}/{len(d_rows)}={v/len(d_rows)*100:.0f}%)" for k, v in top3)
        lines.append(f"  {d:12s}: {top3_str}")
    
    # 100% error samples analysis
    hard_nuts = [r for r in rows if r["error_rate"] == 1.0]
    if hard_nuts:
        lines.append(f"\n--- 100%错误率样本 (n={len(hard_nuts)}) ---")
        dom_counter = Counter()
        for r in hard_nuts:
            stacks = r.get("stack_error_rates", {})
            if stacks:
                dom_counter[max(stacks, key=stacks.get)] += 1
        for k, v in dom_counter.most_common():
            lines.append(f"  {k}: {v} ({v/len(hard_nuts)*100:.0f}%)")
    
    return "\n".join(lines)


# ── Main ──────────────────────────────────────────────────────────────
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"输出目录: {OUTPUT_DIR}")

    all_summaries = []

    for ds in DATASETS:
        rows = load_ranked_json(ds)
        if not rows:
            print(f"[{ds}] 跳过: 无排名数据")
            continue

        print(f"\n{'='*50}")
        print(f" 生成 {ds.upper()} 图表 ...")
        print(f"{'='*50}")

        chart_funcs = [
            ("1_cdf", lambda d=ds: plot_error_rate_cdf(d)),
            ("2_histogram", lambda d=ds: plot_error_rate_histogram(d)),
            ("3_error_type_by_band", lambda d=ds: plot_error_type_by_rate_band(d)),
            ("4_mechanism_by_band", lambda d=ds: plot_mechanism_by_rate_band(d)),
            ("5_radar_error_type", lambda d=ds: plot_error_type_radar_by_difficulty(d)),
            ("6_hard_nut_profile", lambda d=ds: plot_hard_nut_profile(d)),
            ("7_strategy_marginal", lambda d=ds: plot_strategy_marginal_by_difficulty(d)),
            ("8_model_marginal", lambda d=ds: plot_model_marginal_by_difficulty(d)),
            ("9_difficulty_error_heatmap", lambda d=ds: plot_difficulty_error_type_heatmap(d)),
            ("10_strategy_deviation", lambda d=ds: plot_factor_butterfly_by_rate_band(d, "strategy")),
            ("10_model_deviation", lambda d=ds: plot_factor_butterfly_by_rate_band(d, "model")),
            ("11_mechanism_by_difficulty", lambda d=ds: plot_mechanism_by_difficulty_stacked(d)),
            ("12_volatility_boxplot", lambda d=ds: plot_sample_volatility(d)),
            ("13_db_error_rate", lambda d=ds: plot_db_error_rate(d)),
            ("14_error_cooccurrence", lambda d=ds: plot_error_cooccurrence(d)),
            ("15_strategy_transition", lambda d=ds: plot_strategy_transition_benefit(d)),
            ("16_error_type_trend", lambda d=ds: plot_error_type_shift_by_difficulty(d)),
        ]

        for name, func in chart_funcs:
            try:
                out = func()
                if out and out.exists():
                    print(f"  ✓ {name} → {out.name}")
                else:
                    print(f"  - {name} (无数据/跳过)")
            except Exception as e:
                print(f"  ✗ {name}: {e}")

        # Statistical summary
        summary = generate_statistical_summary(ds)
        all_summaries.append(summary)
        print(summary)

    # Write combined summary
    if all_summaries:
        summary_path = OUTPUT_DIR / "deep_analysis_summary.txt"
        summary_path.write_text("\n".join(all_summaries), encoding="utf-8")
        print(f"\n综合摘要已写入: {summary_path}")

    print(f"\n全部完成。输出目录: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    
    all_charts = []
    summary_text = []
    
    for ds in DATASETS:
        print(f"\n=== Processing {ds.upper()} ===")
        
        # Generate summary
        summary_text.append(generate_statistical_summary(ds))
        
        # Generate charts
        chart_funcs = [
            ("CDF", plot_error_rate_cdf),
            ("Histogram", plot_error_rate_histogram),
            ("Error type by rate band", plot_error_type_by_rate_band),
            ("Mechanism by rate band", plot_mechanism_by_rate_band),
            ("Radar", plot_error_type_radar_by_difficulty),
            ("Hard nut profile", plot_hard_nut_profile),
            ("Strategy marginal", plot_strategy_marginal_by_difficulty),
            ("Model marginal", plot_model_marginal_by_difficulty),
            ("Difficulty×error heatmap", plot_difficulty_error_type_heatmap),
            ("Mechanism by difficulty", plot_mechanism_by_difficulty_stacked),
            ("Volatility boxplot", plot_sample_volatility),
            ("DB error rate", plot_db_error_rate),
            ("Error cooccurrence", plot_error_cooccurrence),
            ("Strategy transition", plot_strategy_transition_benefit),
            ("Error type trend", plot_error_type_shift_by_difficulty),
        ]
        
        for name, func in chart_funcs:
            try:
                result = func(ds)
                if result and result.exists():
                    print(f"  ✓ {name}: {result.name}")
                    all_charts.append(str(result))
                else:
                    print(f"  - {name}: skipped (no data)")
            except Exception as e:
                print(f"  ✗ {name}: {e}")
        
        # Factor deviation charts
        for factor in ["strategy", "model"]:
            try:
                result = plot_factor_butterfly_by_rate_band(ds, factor)
                if result and result.exists():
                    print(f"  ✓ {factor} deviation: {result.name}")
                    all_charts.append(str(result))
            except Exception as e:
                print(f"  ✗ {factor} deviation: {e}")
    
    # Write summary
    summary_path = OUTPUT_DIR / "deep_analysis_summary.txt"
    summary_path.write_text("\n".join(summary_text), encoding="utf-8")
    print(f"\nSummary: {summary_path}")
    print(f"Total charts: {len(all_charts)}")


if __name__ == "__main__":
    main()
