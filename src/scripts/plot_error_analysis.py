"""Comprehensive error distribution and error analysis charts.

Reads all experiment JSONL logs, backfills evaluation on the fly,
and generates 10+ charts covering:

A. Error rate overview (dataset x strategy, dataset x model)
B. Error rate vs difficulty gradient
C. Error type distribution (from evaluation error strings)
D. Cross-factor analysis (heatmap, hard-sample frequency, gain/loss)

Usage:
    python -m src.scripts.plot_error_analysis [--output-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

from src.scripts.historical_log_error_support import HistoricalLogErrorResolver, iter_latest_log_records
from src.scripts.reporting_common import (
    MODEL_DISPLAY_NAMES,
    STRATEGY_COLOR_MAP,
    STRATEGY_DISPLAY_NAMES,
    accuracy_to_perf_elo,
    setup_cjk_font,
)

setup_cjk_font()

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Patch

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ── Display config ─────────────────────────────────────────────

STRATEGY_ORDER = ["baseline_direct", "baseline_fewshot", "baseline_fewshot_pro",
                  "self_correction", "workflow", "agent_heuristic",
                  "agent_multi_role", "framework_vanna"]
STRATEGY_SHORT = {
    "baseline_direct": "Direct", "baseline_fewshot": "Few-shot",
    "baseline_fewshot_pro": "Few-shot+", "self_correction": "Self-Corr",
    "workflow": "Workflow", "agent_heuristic": "Agent",
    "agent_multi_role": "Multi-Role", "framework_vanna": "Vanna",
    "baseline_cot": "CoT",
}

MODEL_COLORS: dict[str, str] = {
    "gemini-2.0-flash-lite": "#2b79b3",
    "gemini-2.5-flash-lite": "#ff7f0e",
    "gemini-3.1-flash-lite-preview": "#2ca02c",
    "gemini-3-flash-preview": "#17becf",
    "gemini-3.1-pro-preview": "#9467bd",
    "LongCat-Flash-Lite": "#d62728",
    "deepseek-chat": "#8c564b",
}

SPIDER_DIFF_ORDER = ["easy", "medium", "hard", "extra"]
BIRD_DIFF_ORDER = ["simple", "moderate", "challenging"]
DATASET_ORDER = ["spider", "bird", "cosql"]
DATASET_LABELS = {"spider": "Spider", "bird": "BIRD", "cosql": "CoSQL"}

MIN_CELL_SAMPLES = 10

# ── Error type classification ──────────────────────────────────

ERROR_CATEGORIES = [
    "连接/JOIN", "过滤/WHERE", "列引用", "逻辑/语义",
    "分组/GROUP BY", "聚合", "去重/集合", "结构/语法",
    "执行错误", "空结果", "其他",
]
ERROR_CATEGORY_COLORS = {
    "连接/JOIN": "#2b79b3", "过滤/WHERE": "#9bb7d9",
    "列引用": "#ff7f0e", "逻辑/语义": "#ffb870",
    "分组/GROUP BY": "#2ca02c", "聚合": "#98d784",
    "去重/集合": "#d62728", "结构/语法": "#ff9896",
    "执行错误": "#9467bd", "空结果": "#c5b0d5",
    "其他": "#999999",
}


def classify_error(rec: dict[str, Any]) -> str:
    """Classify error type from evaluation error string and reflection."""
    output = rec.get("output") or {}
    evaluation = output.get("evaluation") or {}
    error_str = str(evaluation.get("error") or "").lower()
    reflection = output.get("reflection") or {}
    explanation = str(reflection.get("explanation") or "").lower()
    combined = error_str + " " + explanation

    if any(k in combined for k in ["no such table", "no such column", "ambiguous column",
                                     "syntax error", "parse error", "near \"",
                                     "sqlite", "operational error", "execution error"]):
        return "执行错误"
    if any(k in combined for k in ["join", "foreign key", "bridge table", "alias",
                                     "table reference"]):
        return "连接/JOIN"
    if any(k in combined for k in ["where", "filter", "condition", "predicate",
                                     "like", "wildcard", "comparison", "boundary",
                                     "case sensitiv"]):
        return "过滤/WHERE"
    if any(k in combined for k in ["column", "projection", "select field", "wrong column",
                                     "missing column"]):
        return "列引用"
    if any(k in combined for k in ["group by", "grouping"]):
        return "分组/GROUP BY"
    if any(k in combined for k in ["aggregate", "aggregation", "count(", "sum(", "avg(",
                                     "min(", "max("]):
        return "聚合"
    if any(k in combined for k in ["distinct", "union", "except", "intersect"]):
        return "去重/集合"
    if any(k in combined for k in ["logic", "misinterpret", "semantic", "wrong approach",
                                     "confusion"]):
        return "逻辑/语义"
    if any(k in combined for k in ["subquery", "structure", "order by", "having",
                                     "limit", "casting"]):
        return "结构/语法"
    if "empty" in combined or "no result" in combined or "0 rows" in combined:
        return "空结果"
    # For wrong-result type errors with no specific keyword
    if "wrong" in error_str or "result" in error_str or "mismatch" in error_str:
        return "逻辑/语义"
    return "其他"


# ── Helpers ────────────────────────────────────────────────────


def _model_label(model: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model, model)


def _strategy_label(strategy: str) -> str:
    return STRATEGY_SHORT.get(strategy, STRATEGY_DISPLAY_NAMES.get(strategy, strategy))


def _save_fig(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.relative_to(PROJECT_ROOT)}")


# ── Data loading ───────────────────────────────────────────────


def _load_spider_difficulty_map() -> dict[str, str]:
    from src.evaluation.spider.evaluation import Evaluator as SpiderEval
    spider_path = PROJECT_ROOT / "data" / "spider" / "dev.json"
    spider = json.loads(spider_path.read_text(encoding="utf-8"))
    ev = SpiderEval()
    return {f"spider_dev_{i}": ev.eval_hardness(s["sql"]) for i, s in enumerate(spider)}


def _load_bird_difficulty_map() -> dict[str, str]:
    bird_path = PROJECT_ROOT / "data" / "bird" / "dev" / "dev.json"
    bird = json.loads(bird_path.read_text(encoding="utf-8"))
    return {f"bird_dev_{i}": s.get("difficulty", "unknown") for i, s in enumerate(bird)}


def _scan_logs() -> list[dict[str, Any]]:
    log_dirs = [PROJECT_ROOT / "log" / "experiments",
                PROJECT_ROOT / "log" / "experiments" / "old"]
    files: list[Path] = []
    for d in log_dirs:
        files.extend(d.glob("*.jsonl"))

    latest: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    for f in sorted(files):
        fname = f.name
        if any(kw in fname for kw in ("reflection", "probe", "closeout", "backfill")):
            continue
        with f.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ds = rec.get("dataset", "")
                strat = rec.get("strategy", "")
                model = rec.get("model", "")
                sid = rec.get("sample_id", "")
                if not all([ds, strat, model, sid]):
                    continue
                if model == "deepseek-v3.2":
                    model = "deepseek-chat"
                    rec["model"] = model
                latest[(ds, strat, model, sid)] = rec
    return list(latest.values())


def _has_execution_match(rec: dict[str, Any]) -> bool | None:
    output = rec.get("output") or {}
    evaluation = output.get("evaluation") or rec.get("evaluation") or {}
    if isinstance(evaluation, dict) and evaluation.get("execution_match") is not None:
        return evaluation["execution_match"]
    em = rec.get("execution_match")
    if em is not None:
        return em
    return None


def _is_success(rec: dict[str, Any]) -> bool:
    output = rec.get("output") or {}
    return (output.get("status") or rec.get("status")) == "success"


def _has_prediction(rec: dict[str, Any]) -> bool:
    output = rec.get("output") or {}
    pred = output.get("predicted_sql") or output.get("final_answer_sql") or rec.get("predicted_sql")
    return bool(pred and (not isinstance(pred, str) or pred.strip()))


def _backfill_evaluation(records: list[dict[str, Any]]) -> int:
    resolver = HistoricalLogErrorResolver("config.yaml", "path.yaml")
    backfilled = 0
    for rec in records:
        em = _has_execution_match(rec)
        if em is not None:
            continue
        if not _is_success(rec) or not _has_prediction(rec):
            continue
        ds = rec.get("dataset", "")
        evaluation = resolver.get_or_compute_evaluation(rec, dataset_hint=ds)
        if evaluation.get("execution_match") is not None:
            backfilled += 1
    return backfilled


def _get_outcome(rec: dict[str, Any]) -> str | None:
    """Returns 'correct', 'wrong', or None (skip)."""
    em = _has_execution_match(rec)
    if em is True:
        return "correct"
    if em is False:
        return "wrong"
    if not _is_success(rec) or not _has_prediction(rec):
        return "wrong"
    return None


# ── Chart A1: Error rate overview by dataset x strategy ────────


def plot_error_rate_by_strategy(records: list[dict[str, Any]], output_path: Path) -> None:
    """Grouped bar: error rate per strategy, one group per dataset."""
    stats: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: {"total": 0, "wrong": 0})
    for rec in records:
        ds, strat = rec.get("dataset", ""), rec.get("strategy", "")
        outcome = _get_outcome(rec)
        if outcome is None:
            continue
        stats[(ds, strat)]["total"] += 1
        if outcome == "wrong":
            stats[(ds, strat)]["wrong"] += 1

    datasets = [d for d in DATASET_ORDER if any(k[0] == d for k in stats)]
    strategies = sorted(
        {k[1] for k in stats},
        key=lambda s: STRATEGY_ORDER.index(s) if s in STRATEGY_ORDER else 99,
    )

    x = np.arange(len(datasets))
    width = 0.8 / max(len(strategies), 1)
    fig, ax = plt.subplots(figsize=(max(10, len(datasets) * 3), 6))

    for i, strat in enumerate(strategies):
        rates = []
        for ds in datasets:
            cell = stats.get((ds, strat))
            if cell and cell["total"] >= MIN_CELL_SAMPLES:
                rates.append(cell["wrong"] / cell["total"] * 100)
            else:
                rates.append(0)
        color = STRATEGY_COLOR_MAP.get(strat, "#999")
        bars = ax.bar(x + i * width - 0.4 + width / 2, rates, width * 0.9,
                      label=_strategy_label(strat), color=color, edgecolor="white", linewidth=0.5)
        for bar, r in zip(bars, rates):
            if r > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, r + 0.5,
                        f"{r:.1f}%", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_LABELS.get(d, d) for d in datasets], fontsize=11)
    ax.set_ylabel("错误率 (%)")
    ax.set_title("各策略在不同数据集上的错误率", fontsize=13, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=min(4, len(strategies)))
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    _save_fig(fig, output_path)


# ── Chart A2: Error rate overview by dataset x model ───────────


def plot_error_rate_by_model(records: list[dict[str, Any]], output_path: Path) -> None:
    """Grouped bar: error rate per model, one group per dataset."""
    stats: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: {"total": 0, "wrong": 0})
    for rec in records:
        ds, model = rec.get("dataset", ""), rec.get("model", "")
        outcome = _get_outcome(rec)
        if outcome is None:
            continue
        stats[(ds, model)]["total"] += 1
        if outcome == "wrong":
            stats[(ds, model)]["wrong"] += 1

    datasets = [d for d in DATASET_ORDER if any(k[0] == d for k in stats)]
    models = sorted(
        {k[1] for k in stats if stats[k]["total"] >= MIN_CELL_SAMPLES},
        key=lambda m: list(MODEL_COLORS.keys()).index(m) if m in MODEL_COLORS else 99,
    )

    x = np.arange(len(datasets))
    width = 0.8 / max(len(models), 1)
    fig, ax = plt.subplots(figsize=(max(12, len(datasets) * 3), 6))

    for i, model in enumerate(models):
        rates = []
        for ds in datasets:
            cell = stats.get((ds, model))
            if cell and cell["total"] >= MIN_CELL_SAMPLES:
                rates.append(cell["wrong"] / cell["total"] * 100)
            else:
                rates.append(0)
        color = MODEL_COLORS.get(model, "#999")
        bars = ax.bar(x + i * width - 0.4 + width / 2, rates, width * 0.9,
                      label=_model_label(model), color=color, edgecolor="white", linewidth=0.5)
        for bar, r in zip(bars, rates):
            if r > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, r + 0.5,
                        f"{r:.1f}%", ha="center", va="bottom", fontsize=7)

    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_LABELS.get(d, d) for d in datasets], fontsize=11)
    ax.set_ylabel("错误率 (%)")
    ax.set_title("各模型在不同数据集上的错误率", fontsize=13, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=min(4, len(models)))
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    _save_fig(fig, output_path)


# ── Chart B1/B2: Error rate vs difficulty ──────────────────────


def plot_error_vs_difficulty(
    records: list[dict[str, Any]],
    diff_maps: dict[str, dict[str, str]],
    dataset: str,
    diff_order: list[str],
    group_by: str,  # "strategy" or "model"
    output_path: Path,
) -> None:
    """Line chart: error rate by difficulty level, one line per group."""
    stats: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: {"total": 0, "wrong": 0})
    for rec in records:
        ds = rec.get("dataset", "")
        if ds != dataset:
            continue
        sid = rec.get("sample_id", "")
        diff = diff_maps.get(ds, {}).get(sid, "unknown")
        group = rec.get(group_by if group_by == "model" else "strategy", "")
        outcome = _get_outcome(rec)
        if outcome is None:
            continue
        stats[(group, diff)]["total"] += 1
        if outcome == "wrong":
            stats[(group, diff)]["wrong"] += 1

    groups = sorted(
        {k[0] for k in list(stats.keys()) if any(stats.get((k[0], d), {}).get("total", 0) >= MIN_CELL_SAMPLES for d in diff_order)},
        key=lambda g: (STRATEGY_ORDER.index(g) if g in STRATEGY_ORDER else
                        list(MODEL_COLORS.keys()).index(g) if g in MODEL_COLORS else 99),
    )

    fig, ax = plt.subplots(figsize=(8, 5.5))
    x = np.arange(len(diff_order))

    for group in groups:
        rates = []
        for diff in diff_order:
            cell = stats.get((group, diff))
            if cell and cell["total"] >= MIN_CELL_SAMPLES:
                rates.append(cell["wrong"] / cell["total"] * 100)
            else:
                rates.append(np.nan)
        label = _strategy_label(group) if group_by == "strategy" else _model_label(group)
        color = (STRATEGY_COLOR_MAP.get(group) if group_by == "strategy"
                 else MODEL_COLORS.get(group, "#999"))
        ax.plot(x, rates, marker="o", linewidth=2, label=label, color=color, markersize=6)
        for xi, r in zip(x, rates):
            if not np.isnan(r):
                ax.annotate(f"{r:.1f}%", (xi, r), textcoords="offset points",
                            xytext=(0, 8), ha="center", fontsize=7, color=color)

    ds_label = DATASET_LABELS.get(dataset, dataset)
    group_label = "策略" if group_by == "strategy" else "模型"
    ax.set_xticks(x)
    ax.set_xticklabels([d.capitalize() for d in diff_order], fontsize=10)
    ax.set_ylabel("错误率 (%)")
    ax.set_xlabel("难度级别")
    ax.set_title(f"{ds_label} - 按{group_label}分组的难度-错误率梯度", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    _save_fig(fig, output_path)


# ── Chart C: Error type distribution ───────────────────────────


def plot_error_type_distribution(
    records: list[dict[str, Any]],
    diff_maps: dict[str, dict[str, str]],
    output_path: Path,
) -> None:
    """Stacked bar: error type breakdown per dataset."""
    type_counts: dict[tuple[str, str], int] = Counter()
    total_wrong: dict[str, int] = Counter()

    for rec in records:
        ds = rec.get("dataset", "")
        outcome = _get_outcome(rec)
        if outcome != "wrong":
            continue
        etype = classify_error(rec)
        type_counts[(ds, etype)] += 1
        total_wrong[ds] += 1

    datasets = [d for d in DATASET_ORDER if total_wrong.get(d, 0) > 0]
    if not datasets:
        return

    fig, ax = plt.subplots(figsize=(max(10, len(datasets) * 3), 6.5))
    x = np.arange(len(datasets))
    width = 0.6
    bottoms = np.zeros(len(datasets))

    for etype in ERROR_CATEGORIES:
        heights = []
        for ds in datasets:
            tw = total_wrong.get(ds, 1)
            heights.append(type_counts.get((ds, etype), 0) / tw * 100)
        bars = ax.bar(x, heights, width, bottom=bottoms,
                      label=etype, color=ERROR_CATEGORY_COLORS.get(etype, "#999"),
                      edgecolor="white", linewidth=0.5)
        bottoms += np.array(heights)

    for i, ds in enumerate(datasets):
        ax.text(i, bottoms[i] + 1, f"n={total_wrong[ds]}",
                ha="center", va="bottom", fontsize=9, color="#444")

    ax.set_xticks(x)
    ax.set_xticklabels([DATASET_LABELS.get(d, d) for d in datasets], fontsize=11)
    ax.set_ylabel("错误类型占比 (%)")
    ax.set_title("各数据集错误类型分布", fontsize=13, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    _save_fig(fig, output_path)


# ── Chart C2: Error type by strategy ───────────────────────────


def plot_error_type_by_strategy(
    records: list[dict[str, Any]],
    dataset: str,
    output_path: Path,
) -> None:
    """Stacked bar: error type breakdown per strategy for a given dataset."""
    type_counts: dict[tuple[str, str], int] = Counter()
    total_wrong: dict[str, int] = Counter()

    for rec in records:
        if rec.get("dataset", "") != dataset:
            continue
        outcome = _get_outcome(rec)
        if outcome != "wrong":
            continue
        strat = rec.get("strategy", "")
        etype = classify_error(rec)
        type_counts[(strat, etype)] += 1
        total_wrong[strat] += 1

    strategies = [s for s in STRATEGY_ORDER if total_wrong.get(s, 0) >= 5]
    if not strategies:
        return

    fig, ax = plt.subplots(figsize=(max(10, len(strategies) * 1.5), 6.5))
    x = np.arange(len(strategies))
    width = 0.7
    bottoms = np.zeros(len(strategies))

    for etype in ERROR_CATEGORIES:
        heights = []
        for strat in strategies:
            tw = total_wrong.get(strat, 1)
            heights.append(type_counts.get((strat, etype), 0) / tw * 100)
        ax.bar(x, heights, width, bottom=bottoms,
               label=etype, color=ERROR_CATEGORY_COLORS.get(etype, "#999"),
               edgecolor="white", linewidth=0.5)
        bottoms += np.array(heights)

    for i, strat in enumerate(strategies):
        ax.text(i, bottoms[i] + 1, f"n={total_wrong[strat]}",
                ha="center", va="bottom", fontsize=8, color="#444")

    ds_label = DATASET_LABELS.get(dataset, dataset)
    ax.set_xticks(x)
    ax.set_xticklabels([_strategy_label(s) for s in strategies], fontsize=9)
    ax.set_ylabel("错误类型占比 (%)")
    ax.set_title(f"{ds_label} - 各策略错误类型构成", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    _save_fig(fig, output_path)


# ── Chart C3: Error type by model ──────────────────────────────


def plot_error_type_by_model(
    records: list[dict[str, Any]],
    dataset: str,
    output_path: Path,
) -> None:
    """Stacked bar: error type breakdown per model for a given dataset."""
    type_counts: dict[tuple[str, str], int] = Counter()
    total_wrong: dict[str, int] = Counter()

    for rec in records:
        if rec.get("dataset", "") != dataset:
            continue
        outcome = _get_outcome(rec)
        if outcome != "wrong":
            continue
        model = rec.get("model", "")
        etype = classify_error(rec)
        type_counts[(model, etype)] += 1
        total_wrong[model] += 1

    models = sorted(
        [m for m in total_wrong if total_wrong[m] >= 5],
        key=lambda m: list(MODEL_COLORS.keys()).index(m) if m in MODEL_COLORS else 99,
    )
    if not models:
        return

    fig, ax = plt.subplots(figsize=(max(10, len(models) * 1.5), 6.5))
    x = np.arange(len(models))
    width = 0.7
    bottoms = np.zeros(len(models))

    for etype in ERROR_CATEGORIES:
        heights = []
        for model in models:
            tw = total_wrong.get(model, 1)
            heights.append(type_counts.get((model, etype), 0) / tw * 100)
        ax.bar(x, heights, width, bottom=bottoms,
               label=etype, color=ERROR_CATEGORY_COLORS.get(etype, "#999"),
               edgecolor="white", linewidth=0.5)
        bottoms += np.array(heights)

    for i, model in enumerate(models):
        ax.text(i, bottoms[i] + 1, f"n={total_wrong[model]}",
                ha="center", va="bottom", fontsize=8, color="#444")

    ds_label = DATASET_LABELS.get(dataset, dataset)
    ax.set_xticks(x)
    ax.set_xticklabels([_model_label(m) for m in models], fontsize=8, rotation=20, ha="right")
    ax.set_ylabel("错误类型占比 (%)")
    ax.set_title(f"{ds_label} - 各模型错误类型构成", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    _save_fig(fig, output_path)


# ── Chart D1: Strategy x Model error rate heatmap ──────────────


def plot_error_heatmap(
    records: list[dict[str, Any]],
    dataset: str,
    output_path: Path,
) -> None:
    """Heatmap: error rate for each (model, strategy) cell."""
    stats: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: {"total": 0, "wrong": 0})
    for rec in records:
        if rec.get("dataset", "") != dataset:
            continue
        model, strat = rec.get("model", ""), rec.get("strategy", "")
        outcome = _get_outcome(rec)
        if outcome is None:
            continue
        stats[(model, strat)]["total"] += 1
        if outcome == "wrong":
            stats[(model, strat)]["wrong"] += 1

    models = sorted(
        {k[0] for k in stats},
        key=lambda m: list(MODEL_COLORS.keys()).index(m) if m in MODEL_COLORS else 99,
    )
    strategies = sorted(
        {k[1] for k in stats},
        key=lambda s: STRATEGY_ORDER.index(s) if s in STRATEGY_ORDER else 99,
    )

    # Filter to cells with enough data
    models = [m for m in models if any(stats.get((m, s), {}).get("total", 0) >= MIN_CELL_SAMPLES for s in strategies)]
    strategies = [s for s in strategies if any(stats.get((m, s), {}).get("total", 0) >= MIN_CELL_SAMPLES for m in models)]

    if len(models) < 2 or len(strategies) < 2:
        return

    matrix = np.full((len(models), len(strategies)), np.nan)
    for i, model in enumerate(models):
        for j, strat in enumerate(strategies):
            cell = stats.get((model, strat))
            if cell and cell["total"] >= MIN_CELL_SAMPLES:
                matrix[i, j] = cell["wrong"] / cell["total"] * 100

    fig, ax = plt.subplots(figsize=(max(8, len(strategies) * 1.2), max(5, len(models) * 0.6)))
    cmap = plt.cm.RdYlGn_r  # Red = high error, Green = low error
    cmap.set_bad(color="#f0f0f0")
    im = ax.imshow(matrix, cmap=cmap, aspect="auto", vmin=0, vmax=100)

    ax.set_xticks(np.arange(len(strategies)))
    ax.set_xticklabels([_strategy_label(s) for s in strategies], fontsize=9, rotation=30, ha="right")
    ax.set_yticks(np.arange(len(models)))
    ax.set_yticklabels([_model_label(m) for m in models], fontsize=9)

    for i in range(len(models)):
        for j in range(len(strategies)):
            val = matrix[i, j]
            if np.isnan(val):
                ax.text(j, i, "N/A", ha="center", va="center", fontsize=8, color="#aaa")
            else:
                cell_data = stats.get((models[i], strategies[j]), {})
                n = cell_data.get("total", 0)
                color = "white" if val > 60 else "black"
                ax.text(j, i, f"{val:.1f}%\n(n={n})", ha="center", va="center",
                        fontsize=7, color=color)

    ds_label = DATASET_LABELS.get(dataset, dataset)
    ax.set_title(f"{ds_label} - 模型×策略 错误率热力图", fontsize=12, fontweight="bold")
    fig.colorbar(im, ax=ax, label="错误率 (%)", shrink=0.8)
    _save_fig(fig, output_path)


# ── Chart D2: Hard sample frequency ───────────────────────────


def plot_hard_sample_frequency(
    records: list[dict[str, Any]],
    diff_maps: dict[str, dict[str, str]],
    dataset: str,
    output_path: Path,
    top_n: int = 40,
) -> None:
    """Horizontal bar: samples that are wrong across the most model-strategy combos."""
    sample_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "wrong": 0})
    for rec in records:
        if rec.get("dataset", "") != dataset:
            continue
        sid = rec.get("sample_id", "")
        outcome = _get_outcome(rec)
        if outcome is None:
            continue
        sample_stats[sid]["total"] += 1
        if outcome == "wrong":
            sample_stats[sid]["wrong"] += 1

    ranked = sorted(
        [(sid, s["wrong"], s["total"]) for sid, s in sample_stats.items() if s["wrong"] > 0],
        key=lambda t: (-t[1] / t[2], -t[1], t[0]),
    )[:top_n]

    if not ranked:
        return

    diff_map = diff_maps.get(dataset, {})
    labels = [f"{sid} ({diff_map.get(sid, '?')})" for sid, _, _ in ranked]
    error_rates = [w / t * 100 for _, w, t in ranked]
    wrong_counts = [w for _, w, _ in ranked]
    total_counts = [t for _, _, t in ranked]

    fig, ax = plt.subplots(figsize=(10, max(6, len(ranked) * 0.3)))
    y = np.arange(len(ranked))
    colors = ["#d62728" if r >= 80 else "#ff7f0e" if r >= 50 else "#2ca02c" for r in error_rates]
    ax.barh(y, error_rates, color=colors, edgecolor="white", linewidth=0.5, height=0.7)
    for yi, (rate, w, t) in zip(y, zip(error_rates, wrong_counts, total_counts)):
        ax.text(rate + 1, yi, f"{rate:.0f}% ({w}/{t})", va="center", fontsize=7)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("错误率 (%)")
    ds_label = DATASET_LABELS.get(dataset, dataset)
    ax.set_title(f"{ds_label} - Top {top_n} 高错误率样本", fontsize=12, fontweight="bold")
    ax.axvline(80, color="#d62728", linestyle="--", linewidth=0.8, alpha=0.5)
    ax.axvline(50, color="#ff7f0e", linestyle=":", linewidth=0.8, alpha=0.5)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    _save_fig(fig, output_path)


# ── Chart D3: Strategy benefit / harm scatter ─────────────────


def plot_strategy_benefit(
    records: list[dict[str, Any]],
    dataset: str,
    output_path: Path,
) -> None:
    """Scatter: x = Direct error rate, y = complex strategy error rate, per model.
    Points below diagonal = strategy helps, above = hurts.
    """
    stats: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: {"total": 0, "wrong": 0})
    for rec in records:
        if rec.get("dataset", "") != dataset:
            continue
        model, strat = rec.get("model", ""), rec.get("strategy", "")
        outcome = _get_outcome(rec)
        if outcome is None:
            continue
        stats[(model, strat)]["total"] += 1
        if outcome == "wrong":
            stats[(model, strat)]["wrong"] += 1

    models = sorted(
        {k[0] for k in stats if stats.get((k[0], "baseline_direct"), {}).get("total", 0) >= MIN_CELL_SAMPLES},
        key=lambda m: list(MODEL_COLORS.keys()).index(m) if m in MODEL_COLORS else 99,
    )
    complex_strategies = ["workflow", "agent_heuristic"]

    fig, ax = plt.subplots(figsize=(8, 7))

    for strat in complex_strategies:
        for model in models:
            direct_cell = stats.get((model, "baseline_direct"))
            complex_cell = stats.get((model, strat))
            if not direct_cell or direct_cell["total"] < MIN_CELL_SAMPLES:
                continue
            if not complex_cell or complex_cell["total"] < MIN_CELL_SAMPLES:
                continue
            dx = direct_cell["wrong"] / direct_cell["total"] * 100
            cy = complex_cell["wrong"] / complex_cell["total"] * 100
            color = MODEL_COLORS.get(model, "#999")
            marker = "o" if strat == "workflow" else "^"
            ax.scatter(dx, cy, c=color, marker=marker, s=100, zorder=3,
                       edgecolors="white", linewidths=0.8)
            ax.annotate(f"{_model_label(model)[:8]}\n{_strategy_label(strat)}",
                        (dx, cy), textcoords="offset points", xytext=(6, 6),
                        fontsize=6, color=color, alpha=0.8)

    # Diagonal line
    lims = [0, max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, "k--", linewidth=0.8, alpha=0.4, label="无变化线")
    ax.fill_between(lims, lims, [lims[1]] * 2, alpha=0.05, color="red")
    ax.fill_between(lims, [0, 0], lims, alpha=0.05, color="green")
    ax.text(lims[1] * 0.7, lims[1] * 0.3, "策略有益\n(错误率↓)", fontsize=9, color="green", alpha=0.5)
    ax.text(lims[1] * 0.3, lims[1] * 0.7, "策略有害\n(错误率↑)", fontsize=9, color="red", alpha=0.5)

    ds_label = DATASET_LABELS.get(dataset, dataset)
    ax.set_xlabel("Direct 策略错误率 (%)")
    ax.set_ylabel("复杂策略错误率 (%)")
    ax.set_title(f"{ds_label} - 复杂策略 vs Direct 错误率", fontsize=12, fontweight="bold")

    # Legend for markers
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#666",
               markersize=8, label="Workflow"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#666",
               markersize=8, label="Agent"),
    ]
    ax.legend(handles=handles, frameon=False, fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.set_aspect("equal")
    _save_fig(fig, output_path)


# ── Chart D4: Error type by difficulty ─────────────────────────


def plot_error_type_by_difficulty(
    records: list[dict[str, Any]],
    diff_maps: dict[str, dict[str, str]],
    dataset: str,
    diff_order: list[str],
    output_path: Path,
) -> None:
    """Stacked bar: error type composition per difficulty level."""
    type_counts: dict[tuple[str, str], int] = Counter()
    total_wrong: dict[str, int] = Counter()

    for rec in records:
        if rec.get("dataset", "") != dataset:
            continue
        outcome = _get_outcome(rec)
        if outcome != "wrong":
            continue
        sid = rec.get("sample_id", "")
        diff = diff_maps.get(dataset, {}).get(sid, "unknown")
        etype = classify_error(rec)
        type_counts[(diff, etype)] += 1
        total_wrong[diff] += 1

    diffs = [d for d in diff_order if total_wrong.get(d, 0) > 0]
    if not diffs:
        return

    fig, ax = plt.subplots(figsize=(max(8, len(diffs) * 2), 6))
    x = np.arange(len(diffs))
    width = 0.6
    bottoms = np.zeros(len(diffs))

    for etype in ERROR_CATEGORIES:
        heights = []
        for diff in diffs:
            tw = total_wrong.get(diff, 1)
            heights.append(type_counts.get((diff, etype), 0) / tw * 100)
        ax.bar(x, heights, width, bottom=bottoms,
               label=etype, color=ERROR_CATEGORY_COLORS.get(etype, "#999"),
               edgecolor="white", linewidth=0.5)
        bottoms += np.array(heights)

    for i, diff in enumerate(diffs):
        ax.text(i, bottoms[i] + 1, f"n={total_wrong[diff]}",
                ha="center", va="bottom", fontsize=9, color="#444")

    ds_label = DATASET_LABELS.get(dataset, dataset)
    ax.set_xticks(x)
    ax.set_xticklabels([d.capitalize() for d in diffs], fontsize=10)
    ax.set_ylabel("错误类型占比 (%)")
    ax.set_title(f"{ds_label} - 各难度级别错误类型构成", fontsize=12, fontweight="bold")
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper right")
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    _save_fig(fig, output_path)


# ── Chart D5: Cross-dataset error correlation ──────────────────


def plot_cross_dataset_correlation(
    records: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Scatter: model error rate on Spider vs BIRD, one point per (model, strategy)."""
    stats: dict[tuple[str, str, str], dict[str, int]] = defaultdict(lambda: {"total": 0, "wrong": 0})
    for rec in records:
        ds, model, strat = rec.get("dataset", ""), rec.get("model", ""), rec.get("strategy", "")
        outcome = _get_outcome(rec)
        if outcome is None:
            continue
        stats[(ds, model, strat)]["total"] += 1
        if outcome == "wrong":
            stats[(ds, model, strat)]["wrong"] += 1

    fig, ax = plt.subplots(figsize=(8, 7))

    for (ds, model, strat), cell in stats.items():
        if ds != "spider" or cell["total"] < MIN_CELL_SAMPLES:
            continue
        bird_cell = stats.get(("bird", model, strat))
        if not bird_cell or bird_cell["total"] < MIN_CELL_SAMPLES:
            continue
        spider_rate = cell["wrong"] / cell["total"] * 100
        bird_rate = bird_cell["wrong"] / bird_cell["total"] * 100
        color = MODEL_COLORS.get(model, "#999")
        marker = "o" if strat == "baseline_direct" else ("s" if strat == "workflow" else "^")
        ax.scatter(spider_rate, bird_rate, c=color, marker=marker, s=80, zorder=3,
                   edgecolors="white", linewidths=0.5)
        ax.annotate(f"{_model_label(model)[:6]}/{_strategy_label(strat)[:4]}",
                    (spider_rate, bird_rate), textcoords="offset points",
                    xytext=(4, 4), fontsize=5.5, color=color, alpha=0.8)

    lims = [0, max(ax.get_xlim()[1], ax.get_ylim()[1])]
    ax.plot(lims, lims, "k--", linewidth=0.8, alpha=0.4)
    ax.set_xlabel("Spider 错误率 (%)")
    ax.set_ylabel("BIRD 错误率 (%)")
    ax.set_title("Spider vs BIRD 错误率相关性", fontsize=12, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.set_aspect("equal")

    from matplotlib.lines import Line2D
    strat_handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="#666", markersize=7, label="Direct"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="#666", markersize=7, label="Workflow"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="#666", markersize=7, label="Agent"),
    ]
    ax.legend(handles=strat_handles, frameon=False, fontsize=8)
    _save_fig(fig, output_path)


# ── Data summary for analysis ─────────────────────────────────


def print_error_summary(records: list[dict[str, Any]], diff_maps: dict[str, dict[str, str]]) -> str:
    """Print and return a text summary of error patterns for analysis."""
    lines: list[str] = []

    # Overall stats per dataset
    lines.append("=" * 70)
    lines.append("错误分析数据摘要")
    lines.append("=" * 70)

    ds_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "correct": 0, "wrong": 0, "skip": 0})
    for rec in records:
        ds = rec.get("dataset", "")
        outcome = _get_outcome(rec)
        if outcome == "correct":
            ds_stats[ds]["correct"] += 1
            ds_stats[ds]["total"] += 1
        elif outcome == "wrong":
            ds_stats[ds]["wrong"] += 1
            ds_stats[ds]["total"] += 1
        else:
            ds_stats[ds]["skip"] += 1

    for ds in DATASET_ORDER:
        if ds not in ds_stats:
            continue
        s = ds_stats[ds]
        rate = s["wrong"] / s["total"] * 100 if s["total"] else 0
        lines.append(f"\n{DATASET_LABELS.get(ds, ds)}: {s['total']} records, "
                     f"{s['correct']} correct, {s['wrong']} wrong ({rate:.1f}%), "
                     f"{s['skip']} skipped")

    # Per strategy
    lines.append("\n\n--- 按策略 ---")
    strat_stats: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: {"total": 0, "wrong": 0})
    for rec in records:
        ds, strat = rec.get("dataset", ""), rec.get("strategy", "")
        outcome = _get_outcome(rec)
        if outcome is None:
            continue
        strat_stats[(ds, strat)]["total"] += 1
        if outcome == "wrong":
            strat_stats[(ds, strat)]["wrong"] += 1

    for ds in DATASET_ORDER:
        lines.append(f"\n  {DATASET_LABELS.get(ds, ds)}:")
        for strat in STRATEGY_ORDER:
            cell = strat_stats.get((ds, strat))
            if not cell or cell["total"] < MIN_CELL_SAMPLES:
                continue
            rate = cell["wrong"] / cell["total"] * 100
            lines.append(f"    {_strategy_label(strat):12s}: {rate:5.1f}% ({cell['wrong']}/{cell['total']})")

    # Per model
    lines.append("\n\n--- 按模型 ---")
    model_stats: dict[tuple[str, str], dict[str, int]] = defaultdict(lambda: {"total": 0, "wrong": 0})
    for rec in records:
        ds, model = rec.get("dataset", ""), rec.get("model", "")
        outcome = _get_outcome(rec)
        if outcome is None:
            continue
        model_stats[(ds, model)]["total"] += 1
        if outcome == "wrong":
            model_stats[(ds, model)]["wrong"] += 1

    for ds in DATASET_ORDER:
        lines.append(f"\n  {DATASET_LABELS.get(ds, ds)}:")
        for model in sorted(model_stats.keys(), key=lambda k: k[1]):
            if model[0] != ds:
                continue
            cell = model_stats[model]
            if cell["total"] < MIN_CELL_SAMPLES:
                continue
            rate = cell["wrong"] / cell["total"] * 100
            lines.append(f"    {_model_label(model[1]):25s}: {rate:5.1f}% ({cell['wrong']}/{cell['total']})")

    # Error type distribution summary
    lines.append("\n\n--- 错误类型分布 ---")
    for ds in DATASET_ORDER:
        type_cnt: Counter[str] = Counter()
        ds_total_wrong = 0
        for rec in records:
            if rec.get("dataset", "") != ds:
                continue
            if _get_outcome(rec) != "wrong":
                continue
            ds_total_wrong += 1
            type_cnt[classify_error(rec)] += 1
        if ds_total_wrong == 0:
            continue
        lines.append(f"\n  {DATASET_LABELS.get(ds, ds)} (共{ds_total_wrong}个错误):")
        for etype in ERROR_CATEGORIES:
            cnt = type_cnt.get(etype, 0)
            if cnt > 0:
                lines.append(f"    {etype:12s}: {cnt:4d} ({cnt / ds_total_wrong * 100:5.1f}%)")

    # Difficulty interaction
    lines.append("\n\n--- 难度-错误率交互 ---")
    for ds, diff_order in [("spider", SPIDER_DIFF_ORDER), ("bird", BIRD_DIFF_ORDER)]:
        lines.append(f"\n  {DATASET_LABELS.get(ds, ds)}:")
        diff_stats: dict[str, dict[str, int]] = defaultdict(lambda: {"total": 0, "wrong": 0})
        for rec in records:
            if rec.get("dataset", "") != ds:
                continue
            sid = rec.get("sample_id", "")
            diff = diff_maps.get(ds, {}).get(sid, "unknown")
            outcome = _get_outcome(rec)
            if outcome is None:
                continue
            diff_stats[diff]["total"] += 1
            if outcome == "wrong":
                diff_stats[diff]["wrong"] += 1
        for diff in diff_order:
            cell = diff_stats.get(diff)
            if cell and cell["total"] > 0:
                rate = cell["wrong"] / cell["total"] * 100
                lines.append(f"    {diff:12s}: {rate:5.1f}% ({cell['wrong']}/{cell['total']})")

    text = "\n".join(lines)
    print(text)
    return text


# ── Main ──────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Comprehensive error analysis charts")
    parser.add_argument("--output-dir", default="report/charts/error_analysis")
    args = parser.parse_args()

    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output: {output_dir.relative_to(PROJECT_ROOT)}")

    print("Loading difficulty maps...")
    spider_diff = _load_spider_difficulty_map()
    bird_diff = _load_bird_difficulty_map()
    diff_maps: dict[str, dict[str, str]] = {"spider": spider_diff, "bird": bird_diff}

    print("Scanning experiment logs...")
    records = _scan_logs()
    print(f"  {len(records)} unique records")

    print("Backfilling missing evaluations...")
    n_bf = _backfill_evaluation(records)
    print(f"  backfilled {n_bf} records")

    # Print data summary
    summary_text = print_error_summary(records, diff_maps)
    (output_dir / "error_summary.txt").write_text(summary_text, encoding="utf-8")

    # ── Chart Group A: Error rate overview ──
    print("\n--- A1: Error rate by strategy ---")
    plot_error_rate_by_strategy(records, output_dir / "A1_error_rate_by_strategy.png")

    print("\n--- A2: Error rate by model ---")
    plot_error_rate_by_model(records, output_dir / "A2_error_rate_by_model.png")

    # ── Chart Group B: Error rate vs difficulty ──
    print("\n--- B1: Spider error vs difficulty (by strategy) ---")
    plot_error_vs_difficulty(records, diff_maps, "spider", SPIDER_DIFF_ORDER,
                             "strategy", output_dir / "B1_spider_error_by_difficulty_strategy.png")

    print("\n--- B2: BIRD error vs difficulty (by strategy) ---")
    plot_error_vs_difficulty(records, diff_maps, "bird", BIRD_DIFF_ORDER,
                             "strategy", output_dir / "B2_bird_error_by_difficulty_strategy.png")

    print("\n--- B3: Spider error vs difficulty (by model) ---")
    plot_error_vs_difficulty(records, diff_maps, "spider", SPIDER_DIFF_ORDER,
                             "model", output_dir / "B3_spider_error_by_difficulty_model.png")

    print("\n--- B4: BIRD error vs difficulty (by model) ---")
    plot_error_vs_difficulty(records, diff_maps, "bird", BIRD_DIFF_ORDER,
                             "model", output_dir / "B4_bird_error_by_difficulty_model.png")

    # ── Chart Group C: Error type distribution ──
    print("\n--- C1: Error type by dataset ---")
    plot_error_type_distribution(records, diff_maps, output_dir / "C1_error_type_by_dataset.png")

    for ds in DATASET_ORDER:
        ds_recs = [r for r in records if r.get("dataset") == ds]
        if len(ds_recs) < 50:
            continue
        print(f"\n--- C2: {ds} error type by strategy ---")
        plot_error_type_by_strategy(records, ds, output_dir / f"C2_{ds}_error_type_by_strategy.png")
        print(f"\n--- C3: {ds} error type by model ---")
        plot_error_type_by_model(records, ds, output_dir / f"C3_{ds}_error_type_by_model.png")

    # ── Chart Group D: Cross-factor analysis ──
    for ds in DATASET_ORDER:
        ds_recs = [r for r in records if r.get("dataset") == ds]
        if len(ds_recs) < 50:
            continue
        print(f"\n--- D1: {ds} error heatmap ---")
        plot_error_heatmap(records, ds, output_dir / f"D1_{ds}_error_heatmap.png")
        print(f"\n--- D2: {ds} hard samples ---")
        plot_hard_sample_frequency(records, diff_maps, ds, output_dir / f"D2_{ds}_hard_samples.png")
        print(f"\n--- D3: {ds} strategy benefit ---")
        plot_strategy_benefit(records, ds, output_dir / f"D3_{ds}_strategy_benefit.png")

    # Error type by difficulty
    print("\n--- D4: Spider error type by difficulty ---")
    plot_error_type_by_difficulty(records, diff_maps, "spider", SPIDER_DIFF_ORDER,
                                  output_dir / "D4_spider_error_type_by_difficulty.png")
    print("\n--- D4: BIRD error type by difficulty ---")
    plot_error_type_by_difficulty(records, diff_maps, "bird", BIRD_DIFF_ORDER,
                                  output_dir / "D4_bird_error_type_by_difficulty.png")

    print("\n--- D5: Cross-dataset correlation ---")
    plot_cross_dataset_correlation(records, output_dir / "D5_cross_dataset_correlation.png")

    print(f"\nDone! Charts saved to {output_dir.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
