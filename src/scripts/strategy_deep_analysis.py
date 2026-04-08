"""策略深度分析 — 第二层：互补性、集成潜力、错误持久性、模型×策略交互。

在 strategy_error_analysis.py (S1-S11) 基础上进一步挖掘:
  D1: 策略互补性 — 各策略修复的样本重叠度 (UpSet-style 柱状图)
  D2: Oracle / 多数投票准确率 — 理论最优 vs 实际
  D3: 错误持久性 — 跨策略始终出错的样本比例 & 其错误类型画像
  D4: 模型×策略交互 — 每个模型从各策略获益的差异
  D5: 跨数据集一致性 — 策略对错误类型的影响是否跨数据集稳定
  D6: 策略"修复难度"曲线 — 按样本被多少策略答对排名，看哪些策略在难样本上更强

数据来源: report/latest_sample_records.jsonl, report/reflection_analysis/error_analysis_records.jsonl
输出到: report/charts/strategy_deep_analysis/
"""

from __future__ import annotations

import json, sys, textwrap
from collections import Counter, defaultdict
from itertools import combinations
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

# ── Paths ─────────────────────────────────────────────────────────────
PROJECT = Path(__file__).resolve().parents[2]
LATEST_RECORDS = PROJECT / "report" / "latest_sample_records.jsonl"
ERROR_RECORDS = PROJECT / "report" / "reflection_analysis" / "error_analysis_records.jsonl"
OUTPUT_DIR = PROJECT / "report" / "charts" / "strategy_deep_analysis"

DATASETS = ["spider", "bird", "cosql"]

ERROR_FAMILY_ORDER = ["连接", "过滤", "列引用", "逻辑", "分组", "聚合", "去重/集合", "结构", "评估/数据", "其他"]
ERROR_FAMILY_COLORS = {
    "连接": "#2b79b3", "过滤": "#9bb7d9", "列引用": "#ff7f0e", "逻辑": "#ffb870",
    "分组": "#2ca02c", "聚合": "#98d784", "去重/集合": "#d62728", "结构": "#ff9896",
    "评估/数据": "#9467bd", "其他": "#c5b0d5",
}

STRATEGY_LABELS = {
    "baseline_direct": "Direct", "baseline_fewshot": "Few-shot",
    "baseline_fewshot_pro": "Few-shot+", "self_correction": "Self-Corr",
    "framework_vanna": "Vanna", "workflow": "Workflow",
    "agent_heuristic": "Agent", "agent_multi_role": "Multi-Role",
}
STRATEGY_ORDER = [
    "baseline_direct", "baseline_fewshot", "baseline_fewshot_pro",
    "self_correction", "framework_vanna",
    "workflow", "agent_heuristic", "agent_multi_role",
]
STRATEGY_COLORS = {
    "baseline_direct": "#1f77b4", "baseline_fewshot": "#aec7e8",
    "baseline_fewshot_pro": "#ff7f0e", "self_correction": "#2ca02c",
    "framework_vanna": "#98df8a", "workflow": "#d62728",
    "agent_heuristic": "#ff9896", "agent_multi_role": "#9467bd",
}
# 主力策略 (样本量足够大)
MAIN_STRATEGIES = ["baseline_direct", "workflow", "agent_heuristic"]

DIFFICULTY_ORDER = {
    "spider": ["easy", "medium", "hard", "extra"],
    "bird": ["simple", "moderate", "challenging"],
}


def sl(s: str) -> str:
    return STRATEGY_LABELS.get(s, s)


# ── Data Loading ──────────────────────────────────────────────────────
def load_jsonl(path: Path) -> list[dict]:
    rows = []
    if path.exists():
        for line in path.read_text("utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    return rows


def is_correct(r: dict) -> bool:
    return bool(r.get("execution_match") or r.get("exact_match"))


# ── D1: 策略互补性 — 修复样本的重叠度 ────────────────────────────────
def plot_d1_complementarity(dataset: str, all_recs: list[dict]) -> Path:
    """对每个 model, 看 Direct 出错但其他策略修复的样本集合之间的重叠。
    用分组柱状图展示: 每个非Direct策略独立修复的样本数 + 与其他策略共享修复的样本数。
    """
    ds = [r for r in all_recs if r["dataset"] == dataset]
    models = sorted(set(r["model"] for r in ds))

    # 只看有足够策略覆盖的模型
    valid_models = []
    for m in models:
        m_recs = [r for r in ds if r["model"] == m]
        strats = set(r["strategy"] for r in m_recs)
        if "baseline_direct" in strats and len(strats & set(MAIN_STRATEGIES)) >= 2:
            valid_models.append(m)

    if not valid_models:
        return Path()

    # Aggregate across models
    # direct_fail_samples: set of (model, sample_id) where Direct fails
    direct_fails = set()
    # strategy_fixes: {strategy: set of (model, sample_id)} that strategy answers correctly
    strategy_fixes: dict[str, set] = defaultdict(set)

    for r in ds:
        key = (r["model"], r["sample_id"])
        if r["strategy"] == "baseline_direct" and not is_correct(r):
            direct_fails.add(key)

    for r in ds:
        key = (r["model"], r["sample_id"])
        if key in direct_fails and r["strategy"] != "baseline_direct" and is_correct(r):
            strategy_fixes[r["strategy"]].add(key)

    # Filter strategies with actual fixes
    fix_strats = [s for s in STRATEGY_ORDER if s != "baseline_direct" and len(strategy_fixes.get(s, set())) > 0]
    if not fix_strats:
        return Path()

    # For each strategy: exclusive fixes (only this strategy fixes) vs shared
    exclusive = {}
    shared = {}
    for s in fix_strats:
        fixes_s = strategy_fixes[s]
        others_union = set()
        for s2 in fix_strats:
            if s2 != s:
                others_union |= strategy_fixes.get(s2, set())
        exclusive[s] = len(fixes_s - others_union)
        shared[s] = len(fixes_s & others_union)

    # Also compute: union of all strategy fixes (total recoverable)
    all_fixed = set()
    for s in fix_strats:
        all_fixed |= strategy_fixes[s]

    fig, ax = plt.subplots(figsize=(max(8, len(fix_strats) * 1.8), 6))
    x = np.arange(len(fix_strats))
    w = 0.5

    bars_excl = ax.bar(x, [exclusive[s] for s in fix_strats], w, label="独有修复",
                        color=[STRATEGY_COLORS.get(s, "#888") for s in fix_strats], edgecolor="white")
    bars_shar = ax.bar(x, [shared[s] for s in fix_strats], w,
                        bottom=[exclusive[s] for s in fix_strats],
                        label="共享修复", alpha=0.5,
                        color=[STRATEGY_COLORS.get(s, "#888") for s in fix_strats], edgecolor="white")

    for i, s in enumerate(fix_strats):
        total = exclusive[s] + shared[s]
        ax.text(i, total + 1, f"{total}", ha="center", va="bottom", fontsize=9, fontweight="bold")
        if exclusive[s] > 0:
            ax.text(i, exclusive[s] / 2, f"{exclusive[s]}", ha="center", va="center", fontsize=8, color="white")

    ax.set_xticks(x)
    ax.set_xticklabels([sl(s) for s in fix_strats], fontsize=10)
    ax.set_ylabel("修复样本数 (Direct出错的)")
    ax.set_title(f"{dataset.upper()} — 各策略对Direct错误的修复互补性\n"
                 f"(Direct出错: {len(direct_fails)}, 至少一个策略修复: {len(all_fixed)}, "
                 f"理论可恢复: {len(all_fixed)/len(direct_fails)*100:.1f}%)" if direct_fails else "",
                 fontsize=12)
    ax.legend(fontsize=9)

    fig.tight_layout()
    out = OUTPUT_DIR / f"D1_complementarity_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── D2: Oracle / 多数投票 / 单策略准确率对比 ─────────────────────────
def plot_d2_oracle_vs_vote(dataset: str, all_recs: list[dict]) -> Path:
    """对每个(model, sample_id), 计算:
    - 各单策略准确率
    - 多数投票准确率(>50%策略答对则判对)
    - Oracle准确率(任意一个策略答对则判对)
    """
    ds = [r for r in all_recs if r["dataset"] == dataset]
    models = sorted(set(r["model"] for r in ds))

    # 只选有多策略的模型
    model_strats: dict[str, set] = defaultdict(set)
    for r in ds:
        model_strats[r["model"]].add(r["strategy"])
    valid_models = [m for m in models if len(model_strats[m] & set(MAIN_STRATEGIES)) >= 2]
    if not valid_models:
        return Path()

    # Per model compute accuracies
    rows = []  # (model, strategy_name, accuracy)
    oracle_rows = []  # (model, oracle_acc, vote_acc)

    for m in valid_models:
        m_recs = [r for r in ds if r["model"] == m]
        strats = sorted(model_strats[m] & set(STRATEGY_ORDER))
        samples = sorted(set(r["sample_id"] for r in m_recs))

        # Build (sample, strategy) -> correct
        lookup = {}
        for r in m_recs:
            lookup[(r["sample_id"], r["strategy"])] = is_correct(r)

        for s in strats:
            n = sum(1 for sid in samples if (sid, s) in lookup)
            c = sum(1 for sid in samples if lookup.get((sid, s), False))
            if n > 0:
                rows.append((m, s, c / n * 100, n))

        # Oracle and vote: only over samples covered by ALL main strategies for this model
        main_strats_present = [s for s in MAIN_STRATEGIES if s in model_strats[m]]
        if len(main_strats_present) >= 2:
            common_samples = set(samples)
            for s in main_strats_present:
                common_samples &= {sid for sid in samples if (sid, s) in lookup}

            n_common = len(common_samples)
            if n_common > 0:
                oracle_correct = sum(1 for sid in common_samples
                                     if any(lookup.get((sid, s), False) for s in main_strats_present))
                vote_correct = sum(1 for sid in common_samples
                                   if sum(lookup.get((sid, s), False) for s in main_strats_present) > len(main_strats_present) / 2)
                oracle_rows.append((m, oracle_correct / n_common * 100, vote_correct / n_common * 100, n_common))

    if not rows:
        return Path()

    # Plot: grouped bar — each model, bars = strategies + vote + oracle
    fig, ax = plt.subplots(figsize=(max(10, len(valid_models) * 3), 6))

    strats_in_data = []
    for s in STRATEGY_ORDER:
        if any(r[1] == s for r in rows):
            strats_in_data.append(s)

    n_bars = len(strats_in_data) + 2  # + vote + oracle
    group_width = 0.8
    bar_w = group_width / n_bars
    x = np.arange(len(valid_models))

    for j, s in enumerate(strats_in_data):
        vals = []
        for m in valid_models:
            match = [r for r in rows if r[0] == m and r[1] == s]
            vals.append(match[0][2] if match else 0)
        offset = (j - n_bars / 2 + 0.5) * bar_w
        ax.bar(x + offset, vals, bar_w, label=sl(s),
               color=STRATEGY_COLORS.get(s, "#888"), edgecolor="white", linewidth=0.5)

    # Vote
    vote_vals = []
    oracle_vals = []
    for m in valid_models:
        match = [r for r in oracle_rows if r[0] == m]
        if match:
            oracle_vals.append(match[0][1])
            vote_vals.append(match[0][2])
        else:
            oracle_vals.append(0)
            vote_vals.append(0)

    j = len(strats_in_data)
    offset = (j - n_bars / 2 + 0.5) * bar_w
    ax.bar(x + offset, vote_vals, bar_w, label="多数投票", color="#444444", edgecolor="white", linewidth=0.5)
    j += 1
    offset = (j - n_bars / 2 + 0.5) * bar_w
    ax.bar(x + offset, oracle_vals, bar_w, label="Oracle (任一正确)", color="#ffd700", edgecolor="#666", linewidth=0.5)

    ax.set_xticks(x)
    model_short = [m.replace("gemini-", "g-").replace("-preview", "") for m in valid_models]
    ax.set_xticklabels(model_short, fontsize=9, rotation=30, ha="right")
    ax.set_ylabel("准确率 (%)")
    ax.set_title(f"{dataset.upper()} — 单策略 vs 多数投票 vs Oracle 准确率", fontsize=13)
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax.set_ylim(0, 105)
    ax.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.0f%%"))

    fig.tight_layout()
    out = OUTPUT_DIR / f"D2_oracle_vs_vote_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── D3: 错误持久性分析 — 永远做错的样本 ──────────────────────────────
def plot_d3_error_persistence(dataset: str, all_recs: list[dict], err_recs: list[dict]) -> Path:
    """样本按"被答对的策略数"分组，展示每组的错误类型构成。
    关注: 0策略答对(全错)的样本群体画像。"""
    ds = [r for r in all_recs if r["dataset"] == dataset]
    ds_err = [r for r in err_recs if r["dataset"] == dataset]

    # Per (model, sample_id): how many strategies got it right?
    sample_strats: dict[tuple, dict] = defaultdict(lambda: {"total": 0, "correct": 0, "strats": set()})
    for r in ds:
        key = (r["model"], r["sample_id"])
        sample_strats[key]["total"] += 1
        sample_strats[key]["strats"].add(r["strategy"])
        if is_correct(r):
            sample_strats[key]["correct"] += 1

    # Only consider samples tested by >= 2 strategies
    multi_strat = {k: v for k, v in sample_strats.items() if len(v["strats"]) >= 2}
    if not multi_strat:
        return Path()

    # Group by #correct strategies
    max_correct = max(v["correct"] for v in multi_strat.values())
    groups = defaultdict(set)  # correct_count -> set of (model, sample_id)
    for k, v in multi_strat.items():
        groups[v["correct"]].add(k)

    # Error family distribution for each persistence group
    err_lookup = {}
    for r in ds_err:
        key = (r["model"], r["sample_id"], r["strategy"])
        err_lookup[key] = r

    n_groups = min(max_correct + 1, 8)  # cap at 8 groups
    group_labels = []
    group_fam_weights = []

    for gc in range(n_groups):
        if gc == n_groups - 1 and max_correct >= n_groups:
            label = f"{gc}+"
            keys = set()
            for c in range(gc, max_correct + 1):
                keys |= groups.get(c, set())
        else:
            label = str(gc)
            keys = groups.get(gc, set())

        if not keys:
            group_labels.append(label)
            group_fam_weights.append({f: 0 for f in ERROR_FAMILY_ORDER})
            continue

        # Collect error family weights for these samples
        fam_w = defaultdict(float)
        total_w = 0
        for model, sid in keys:
            # Find any error records for this sample
            for r in ds_err:
                if r["model"] == model and r["sample_id"] == sid:
                    for ew in r.get("error_family_weights", []):
                        fam_w[ew["label"]] += ew["weight"]
                        total_w += ew["weight"]

        group_labels.append(label)
        if total_w > 0:
            group_fam_weights.append({f: fam_w.get(f, 0) / total_w * 100 for f in ERROR_FAMILY_ORDER})
        else:
            group_fam_weights.append({f: 0 for f in ERROR_FAMILY_ORDER})

    # Stacked bar chart
    fig, (ax_count, ax_fam) = plt.subplots(2, 1, figsize=(max(10, n_groups * 1.5), 10),
                                            gridspec_kw={"height_ratios": [1, 2]})

    # Top: sample counts per group
    counts = []
    for gc in range(n_groups):
        if gc == n_groups - 1 and max_correct >= n_groups:
            c = sum(len(groups.get(i, set())) for i in range(gc, max_correct + 1))
        else:
            c = len(groups.get(gc, set()))
        counts.append(c)

    total_samples = sum(counts)
    bars = ax_count.bar(range(n_groups), counts, color="#5b9bd5", edgecolor="white")
    for i, (c, lbl) in enumerate(zip(counts, group_labels)):
        ax_count.text(i, c + total_samples * 0.01, f"{c}\n({c/total_samples*100:.1f}%)",
                      ha="center", va="bottom", fontsize=8)
    ax_count.set_xticks(range(n_groups))
    ax_count.set_xticklabels(group_labels)
    ax_count.set_ylabel("样本数")
    ax_count.set_title(f"{dataset.upper()} — 样本按「答对策略数」分布", fontsize=12)

    # Bottom: error family stacked bars
    x = np.arange(n_groups)
    bottoms = np.zeros(n_groups)
    for fam in ERROR_FAMILY_ORDER:
        vals = np.array([gfw.get(fam, 0) for gfw in group_fam_weights])
        ax_fam.bar(x, vals, bottom=bottoms, label=fam,
                   color=ERROR_FAMILY_COLORS.get(fam, "#888"), edgecolor="white", linewidth=0.3)
        for i, v in enumerate(vals):
            if v > 7:
                ax_fam.text(i, bottoms[i] + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=7)
        bottoms += vals

    ax_fam.set_xticks(x)
    ax_fam.set_xticklabels(group_labels)
    ax_fam.set_xlabel("答对该样本的策略数 (0=全部策略都错)")
    ax_fam.set_ylabel("错误类型占比 (%)")
    ax_fam.set_title("各持久性组的错误类型构成", fontsize=12)
    ax_fam.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax_fam.set_ylim(0, 105)

    fig.tight_layout()
    out = OUTPUT_DIR / f"D3_error_persistence_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── D4: 模型×策略交互 — 哪些模型从哪些策略获益 ──────────────────────
def plot_d4_model_strategy_benefit(dataset: str, all_recs: list[dict]) -> Path:
    """热力图: 行=模型, 列=策略, 值=该策略相对该模型Direct的准确率增益(pp)."""
    ds = [r for r in all_recs if r["dataset"] == dataset]
    models = sorted(set(r["model"] for r in ds))
    model_strats = defaultdict(set)
    for r in ds:
        model_strats[r["model"]].add(r["strategy"])

    valid_models = [m for m in models
                    if "baseline_direct" in model_strats[m]
                    and len(model_strats[m] & set(STRATEGY_ORDER)) >= 2]
    if not valid_models:
        return Path()

    other_strats = [s for s in STRATEGY_ORDER if s != "baseline_direct"
                    and any(s in model_strats[m] for m in valid_models)]
    if not other_strats:
        return Path()

    def acc(m: str, s: str) -> float | None:
        recs = [r for r in ds if r["model"] == m and r["strategy"] == s]
        if not recs:
            return None
        return sum(is_correct(r) for r in recs) / len(recs) * 100

    matrix = np.full((len(valid_models), len(other_strats)), np.nan)
    counts = np.zeros((len(valid_models), len(other_strats)), dtype=int)

    for i, m in enumerate(valid_models):
        direct_acc = acc(m, "baseline_direct")
        if direct_acc is None:
            continue
        for j, s in enumerate(other_strats):
            s_acc = acc(m, s)
            if s_acc is not None:
                matrix[i, j] = s_acc - direct_acc
                counts[i, j] = sum(1 for r in ds if r["model"] == m and r["strategy"] == s)

    fig, ax = plt.subplots(figsize=(max(10, len(other_strats) * 2), max(5, len(valid_models) * 0.9)))
    vmax = max(abs(np.nanmin(matrix)), abs(np.nanmax(matrix)), 10)
    im = ax.imshow(matrix, cmap="RdYlGn", aspect="auto", vmin=-vmax, vmax=vmax)

    ax.set_xticks(range(len(other_strats)))
    ax.set_xticklabels([sl(s) for s in other_strats], fontsize=10, rotation=30, ha="right")
    model_short = [m.replace("gemini-", "g-").replace("-preview", "") for m in valid_models]
    ax.set_yticks(range(len(valid_models)))
    ax.set_yticklabels(model_short, fontsize=10)

    for i in range(len(valid_models)):
        for j in range(len(other_strats)):
            v = matrix[i, j]
            n = counts[i, j]
            if not np.isnan(v):
                color = "white" if abs(v) > vmax * 0.6 else "black"
                ax.text(j, i, f"{v:+.1f}\n(n={n})", ha="center", va="center", fontsize=8, color=color)

    plt.colorbar(im, ax=ax, label="准确率增益 vs Direct (pp)")
    ax.set_title(f"{dataset.upper()} — 模型×策略准确率增益 (相对Direct)", fontsize=13)

    fig.tight_layout()
    out = OUTPUT_DIR / f"D4_model_strategy_benefit_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── D5: 跨数据集策略一致性 ───────────────────────────────────────────
def plot_d5_cross_dataset_consistency(all_recs: list[dict], err_recs: list[dict]) -> Path:
    """散点/矩阵: 对主力策略(Agent, Workflow), 比较它们在不同数据集上对各错误类型的
    影响 (vs Direct的偏差) 是否一致。"""
    pairs = [("spider", "bird"), ("spider", "cosql"), ("bird", "cosql")]
    compare_strats = [s for s in MAIN_STRATEGIES if s != "baseline_direct"]
    if not compare_strats:
        return Path()

    fig, axes = plt.subplots(len(compare_strats), len(pairs),
                              figsize=(5 * len(pairs), 5 * len(compare_strats)),
                              squeeze=False)

    def compute_family_rate_diff(dataset: str, strategy: str) -> dict[str, float]:
        ds_all = [r for r in all_recs if r["dataset"] == dataset]
        ds_err = [r for r in err_recs if r["dataset"] == dataset]

        def rate(strat: str) -> dict[str, float]:
            s_all = [r for r in ds_all if r["strategy"] == strat]
            s_err = [r for r in ds_err if r["strategy"] == strat]
            n = len(s_all)
            if n == 0:
                return {}
            fam_w: dict[str, float] = defaultdict(float)
            for r in s_err:
                for ew in r.get("error_family_weights", []):
                    fam_w[ew["label"]] += ew["weight"]
            return {f: fam_w.get(f, 0) / n * 100 for f in ERROR_FAMILY_ORDER}

        direct_r = rate("baseline_direct")
        strat_r = rate(strategy)
        if not direct_r or not strat_r:
            return {}
        return {f: strat_r.get(f, 0) - direct_r.get(f, 0) for f in ERROR_FAMILY_ORDER}

    for row, strat in enumerate(compare_strats):
        for col, (ds1, ds2) in enumerate(pairs):
            ax = axes[row][col]
            diff1 = compute_family_rate_diff(ds1, strat)
            diff2 = compute_family_rate_diff(ds2, strat)

            if not diff1 or not diff2:
                ax.set_title(f"{sl(strat)}: {ds1} vs {ds2}\n(数据不足)")
                continue

            xs, ys, labels, colors = [], [], [], []
            for fam in ERROR_FAMILY_ORDER:
                if fam in diff1 and fam in diff2:
                    xs.append(diff1[fam])
                    ys.append(diff2[fam])
                    labels.append(fam)
                    colors.append(ERROR_FAMILY_COLORS.get(fam, "#888"))

            ax.scatter(xs, ys, c=colors, s=80, edgecolors="black", linewidths=0.5, zorder=3)
            for x, y, lbl in zip(xs, ys, labels):
                ax.annotate(lbl, (x, y), textcoords="offset points", xytext=(5, 5), fontsize=7)

            # Reference line y=x
            lim = max(max(abs(v) for v in xs + ys) * 1.2, 1)
            ax.plot([-lim, lim], [-lim, lim], "k--", alpha=0.3, linewidth=0.8)
            ax.axhline(0, color="gray", linewidth=0.5)
            ax.axvline(0, color="gray", linewidth=0.5)

            ax.set_xlabel(f"{ds1}上的偏差 (pp)")
            ax.set_ylabel(f"{ds2}上的偏差 (pp)")
            ax.set_title(f"{sl(strat)}: {ds1.upper()} vs {ds2.upper()}", fontsize=11)
            ax.set_xlim(-lim, lim)
            ax.set_ylim(-lim, lim)
            ax.set_aspect("equal")

    fig.suptitle("策略对错误类型的影响跨数据集一致性\n(点在对角线上=影响一致, 偏离=数据集依赖)", fontsize=13, y=1.02)
    fig.tight_layout()
    out = OUTPUT_DIR / "D5_cross_dataset_consistency.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── D6: 策略"修复难度"曲线 ───────────────────────────────────────────
def plot_d6_difficulty_curve(dataset: str, all_recs: list[dict]) -> Path:
    """X轴=样本"难度"(被答对的模型×策略组合比例), Y轴=各策略在该难度段的准确率。
    类似 item-response curve。"""
    ds = [r for r in all_recs if r["dataset"] == dataset]

    # Compute per-sample difficulty: fraction of (model, strategy) combos that get it right
    sample_stats: dict[str, dict] = defaultdict(lambda: {"total": 0, "correct": 0})
    for r in ds:
        sid = r["sample_id"]
        sample_stats[sid]["total"] += 1
        if is_correct(r):
            sample_stats[sid]["correct"] += 1

    # Only samples with >= 3 attempts
    valid_samples = {sid: v["correct"] / v["total"]
                     for sid, v in sample_stats.items() if v["total"] >= 3}
    if not valid_samples:
        return Path()

    # Bin samples by difficulty (0-20%, 20-40%, ..., 80-100%)
    bins = [(0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
    bin_labels = ["0-20%", "20-40%", "40-60%", "60-80%", "80-100%"]

    strats_present = [s for s in STRATEGY_ORDER if any(r["strategy"] == s for r in ds)]

    fig, ax = plt.subplots(figsize=(10, 6))

    for s in strats_present:
        s_recs = [r for r in ds if r["strategy"] == s]
        ys = []
        for lo, hi in bins:
            bin_samples = {sid for sid, d in valid_samples.items() if lo <= d < hi}
            bin_recs = [r for r in s_recs if r["sample_id"] in bin_samples]
            if bin_recs:
                ys.append(sum(is_correct(r) for r in bin_recs) / len(bin_recs) * 100)
            else:
                ys.append(np.nan)
        ax.plot(range(len(bins)), ys, marker="o", label=sl(s),
                color=STRATEGY_COLORS.get(s, "#888"), linewidth=2, markersize=6)

    ax.set_xticks(range(len(bins)))
    ax.set_xticklabels(bin_labels, fontsize=10)
    ax.set_xlabel("样本整体正确率 (越低=越难)")
    ax.set_ylabel("策略准确率 (%)")
    ax.set_title(f"{dataset.upper()} — 各策略在不同难度样本上的准确率曲线\n"
                 f"(X轴: 样本被所有模型×策略答对的比例)", fontsize=12)
    ax.legend(loc="upper left", fontsize=9)
    ax.set_ylim(-5, 105)
    ax.grid(alpha=0.3)

    # Annotate sample counts per bin
    for i, (lo, hi) in enumerate(bins):
        n = sum(1 for sid, d in valid_samples.items() if lo <= d < hi)
        ax.text(i, -3, f"(n={n})", ha="center", fontsize=7, color="gray")

    fig.tight_layout()
    out = OUTPUT_DIR / f"D6_difficulty_curve_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── D7: 策略"独特失败"分析 — 只有该策略才会犯的错 ─────────────────
def plot_d7_unique_failures(dataset: str, all_recs: list[dict], err_recs: list[dict]) -> Path:
    """与D1互补: 找只有该策略失败而其他策略成功的样本, 分析其错误类型。"""
    ds = [r for r in all_recs if r["dataset"] == dataset]
    ds_err = [r for r in err_recs if r["dataset"] == dataset]

    # Build lookup
    lookup = {}
    for r in ds:
        lookup[(r["model"], r["sample_id"], r["strategy"])] = is_correct(r)

    # For main strategies, find cases where THIS strategy fails but ALL others succeed
    strats_present = [s for s in MAIN_STRATEGIES if any(r["strategy"] == s for r in ds)]
    if len(strats_present) < 2:
        return Path()

    unique_fail_counts: dict[str, int] = {}
    unique_fail_families: dict[str, dict] = {}

    for target in strats_present:
        others = [s for s in strats_present if s != target]
        unique_fails = set()

        # Get all (model, sample_id) combos tested by target and at least one other
        target_keys = {(r["model"], r["sample_id"]) for r in ds if r["strategy"] == target}

        for model, sid in target_keys:
            if not lookup.get((model, sid, target), True):  # target failed
                # Check if all others that tested this sample succeeded
                others_tested = [s for s in others if (model, sid, s) in lookup]
                if others_tested and all(lookup.get((model, sid, s), False) for s in others_tested):
                    unique_fails.add((model, sid))

        unique_fail_counts[target] = len(unique_fails)

        # Error family breakdown
        fam_w = defaultdict(float)
        total_w = 0
        for r in ds_err:
            if r["strategy"] == target and (r["model"], r["sample_id"]) in unique_fails:
                for ew in r.get("error_family_weights", []):
                    fam_w[ew["label"]] += ew["weight"]
                    total_w += ew["weight"]
        if total_w > 0:
            unique_fail_families[target] = {f: fam_w.get(f, 0) / total_w * 100 for f in ERROR_FAMILY_ORDER}
        else:
            unique_fail_families[target] = {f: 0 for f in ERROR_FAMILY_ORDER}

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), gridspec_kw={"width_ratios": [1, 2]})

    # Left: count of unique failures
    x = np.arange(len(strats_present))
    colors = [STRATEGY_COLORS.get(s, "#888") for s in strats_present]
    bars = ax1.bar(x, [unique_fail_counts[s] for s in strats_present], color=colors, edgecolor="white")
    for i, s in enumerate(strats_present):
        ax1.text(i, unique_fail_counts[s] + 1, str(unique_fail_counts[s]),
                 ha="center", va="bottom", fontsize=10, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels([sl(s) for s in strats_present], fontsize=11)
    ax1.set_ylabel("独有失败样本数")
    ax1.set_title("各策略的独有失败数量", fontsize=12)

    # Right: stacked bar of error families for unique failures
    bottoms = np.zeros(len(strats_present))
    for fam in ERROR_FAMILY_ORDER:
        vals = np.array([unique_fail_families[s].get(fam, 0) for s in strats_present])
        ax2.bar(x, vals, bottom=bottoms, label=fam,
                color=ERROR_FAMILY_COLORS.get(fam, "#888"), edgecolor="white", linewidth=0.3)
        for i, v in enumerate(vals):
            if v > 7:
                ax2.text(i, bottoms[i] + v / 2, f"{v:.0f}%", ha="center", va="center", fontsize=7)
        bottoms += vals

    ax2.set_xticks(x)
    ax2.set_xticklabels([sl(s) for s in strats_present], fontsize=11)
    ax2.set_ylabel("错误类型占比 (%)")
    ax2.set_title("独有失败的错误类型构成", fontsize=12)
    ax2.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    ax2.set_ylim(0, 105)

    fig.suptitle(f"{dataset.upper()} — 策略独有失败分析\n(仅该策略出错、其余主力策略正确的样本)", fontsize=13)
    fig.tight_layout()
    out = OUTPUT_DIR / f"D7_unique_failures_{dataset}.png"
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return out


# ── 汇总文本 ─────────────────────────────────────────────────────────
def write_summary(all_recs: list[dict], err_recs: list[dict]) -> Path:
    lines = []

    for dataset in DATASETS:
        ds = [r for r in all_recs if r["dataset"] == dataset]
        ds_err = [r for r in err_recs if r["dataset"] == dataset]
        if not ds:
            continue

        lines.append("=" * 60)
        lines.append(f" {dataset.upper()} 策略深度分析")
        lines.append("=" * 60)

        # Per-sample difficulty stats
        sample_stats = defaultdict(lambda: {"total": 0, "correct": 0, "strats": set()})
        for r in ds:
            key = (r["model"], r["sample_id"])
            sample_stats[key]["total"] += 1
            sample_stats[key]["strats"].add(r["strategy"])
            if is_correct(r):
                sample_stats[key]["correct"] += 1

        multi = {k: v for k, v in sample_stats.items() if len(v["strats"]) >= 2}
        always_wrong = sum(1 for v in multi.values() if v["correct"] == 0)
        always_right = sum(1 for v in multi.values() if v["correct"] == v["total"])
        lines.append(f"\n--- 样本持久性 (多策略测试, n={len(multi)}) ---")
        lines.append(f"  全错: {always_wrong} ({always_wrong/len(multi)*100:.1f}%)")
        lines.append(f"  全对: {always_right} ({always_right/len(multi)*100:.1f}%)")

        # Strategy complementarity
        direct_fails = set()
        strategy_fixes = defaultdict(set)
        for r in ds:
            key = (r["model"], r["sample_id"])
            if r["strategy"] == "baseline_direct" and not is_correct(r):
                direct_fails.add(key)
        for r in ds:
            key = (r["model"], r["sample_id"])
            if key in direct_fails and r["strategy"] != "baseline_direct" and is_correct(r):
                strategy_fixes[r["strategy"]].add(key)

        all_fixed = set()
        for fixes in strategy_fixes.values():
            all_fixed |= fixes

        if direct_fails:
            lines.append(f"\n--- 策略互补性 (Direct出错: {len(direct_fails)}) ---")
            lines.append(f"  至少一个策略修复: {len(all_fixed)} ({len(all_fixed)/len(direct_fails)*100:.1f}%)")
            for s in STRATEGY_ORDER:
                if s in strategy_fixes and s != "baseline_direct":
                    n = len(strategy_fixes[s])
                    lines.append(f"  {sl(s):12s}: 修复 {n} ({n/len(direct_fails)*100:.1f}%)")

        # Unique failures per main strategy
        lookup = {}
        for r in ds:
            lookup[(r["model"], r["sample_id"], r["strategy"])] = is_correct(r)

        strats_present = [s for s in MAIN_STRATEGIES if any(r["strategy"] == s for r in ds)]
        if len(strats_present) >= 2:
            lines.append(f"\n--- 独有失败 (仅该策略错, 其余主力策略对) ---")
            for target in strats_present:
                others = [s for s in strats_present if s != target]
                count = 0
                target_keys = {(r["model"], r["sample_id"]) for r in ds if r["strategy"] == target}
                for model, sid in target_keys:
                    if not lookup.get((model, sid, target), True):
                        others_tested = [s for s in others if (model, sid, s) in lookup]
                        if others_tested and all(lookup.get((model, sid, s), False) for s in others_tested):
                            count += 1
                lines.append(f"  {sl(target):12s}: {count}")

        lines.append("")

    out = OUTPUT_DIR / "deep_analysis_summary.txt"
    out.write_text("\n".join(lines), encoding="utf-8")
    return out


# ── Main ──────────────────────────────────────────────────────────────
def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("加载数据...")
    all_recs = load_jsonl(LATEST_RECORDS)
    err_recs = load_jsonl(ERROR_RECORDS)
    print(f"  总记录: {len(all_recs)}, 错误记录: {len(err_recs)}")

    generated = []

    for dataset in DATASETS:
        print(f"\n{'='*50}")
        print(f"  {dataset.upper()}")
        print(f"{'='*50}")

        print("  D1: 策略互补性...")
        p = plot_d1_complementarity(dataset, all_recs)
        if p and p.exists():
            generated.append(p)
            print(f"    → {p.name}")

        print("  D2: Oracle vs 投票...")
        p = plot_d2_oracle_vs_vote(dataset, all_recs)
        if p and p.exists():
            generated.append(p)
            print(f"    → {p.name}")

        print("  D3: 错误持久性...")
        p = plot_d3_error_persistence(dataset, all_recs, err_recs)
        if p and p.exists():
            generated.append(p)
            print(f"    → {p.name}")

        print("  D4: 模型×策略获益...")
        p = plot_d4_model_strategy_benefit(dataset, all_recs)
        if p and p.exists():
            generated.append(p)
            print(f"    → {p.name}")

        print("  D6: 难度曲线...")
        p = plot_d6_difficulty_curve(dataset, all_recs)
        if p and p.exists():
            generated.append(p)
            print(f"    → {p.name}")

        print("  D7: 独有失败...")
        p = plot_d7_unique_failures(dataset, all_recs, err_recs)
        if p and p.exists():
            generated.append(p)
            print(f"    → {p.name}")

    print("\n  D5: 跨数据集一致性...")
    p = plot_d5_cross_dataset_consistency(all_recs, err_recs)
    if p and p.exists():
        generated.append(p)
        print(f"    → {p.name}")

    print("\n  汇总文本...")
    p = write_summary(all_recs, err_recs)
    if p and p.exists():
        generated.append(p)
        print(f"    → {p.name}")

    print(f"\n完成! 共生成 {len(generated)} 个文件到 {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
