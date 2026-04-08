"""Difficulty-stratified accuracy analysis charts (ELO version).

Generates 6 chart groups:
1. Spider difficulty gradient (3 separate PNGs: direct / workflow / agent) - Performance ELO
2. BIRD difficulty gradient (3 separate PNGs) - Performance ELO
3. Spider Extra battlefield - all-strategy bar chart - Performance ELO
4. Spider Extra battlefield - strategy x model heatmap - Performance ELO
5. Spider difficulty x strategy gain interaction (pp, unchanged - diff metric)
6. DeepSeek vs Gemini comparison (BIRD + CoSQL) - Performance ELO

Evaluation backfill:
- Records with execution_match=None are evaluated on the fly using
  HistoricalLogErrorResolver so that gemini-3-flash-preview and other runs
  with missing evaluation data are included in charts.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

from src.scripts.historical_log_error_support import HistoricalLogErrorResolver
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ── Display / ordering config ─────────────────────────────────

MODEL_COLORS: dict[str, str] = {
    "gemini-2.0-flash-lite": "#2b79b3",
    "gemini-2.5-flash-lite": "#ff7f0e",
    "gemini-3.1-flash-lite-preview": "#2ca02c",
    "gemini-3-flash-preview": "#17becf",
    "gemini-3.1-pro-preview": "#9467bd",
    "LongCat-Flash-Lite": "#d62728",
    "deepseek-chat": "#8c564b",
}

MODEL_MARKERS: dict[str, str] = {
    "gemini-2.0-flash-lite": "o",
    "gemini-2.5-flash-lite": "s",
    "gemini-3.1-flash-lite-preview": "^",
    "gemini-3-flash-preview": "D",
    "gemini-3.1-pro-preview": "v",
    "LongCat-Flash-Lite": "P",
    "deepseek-chat": "X",
}

SPIDER_DIFF_ORDER = ["easy", "medium", "hard", "extra"]
BIRD_DIFF_ORDER = ["simple", "moderate", "challenging"]

SPIDER_A_MODELS = [
    "gemini-2.0-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "LongCat-Flash-Lite",
]

BIRD_COSQL_A_MODELS = [
    "gemini-2.0-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "deepseek-chat",
]

CORE_STRATEGIES = ["baseline_direct", "workflow", "agent_heuristic"]

# Minimum samples required to consider a cell valid
MIN_CELL_SAMPLES = 10


def _model_label(model: str) -> str:
    return MODEL_DISPLAY_NAMES.get(model, model)


def _strategy_label(strategy: str) -> str:
    return STRATEGY_DISPLAY_NAMES.get(strategy, strategy)


def _acc_to_elo(acc_pct: float) -> float:
    """Convert accuracy in percent (0-100) to Performance ELO."""
    return accuracy_to_perf_elo(acc_pct / 100.0)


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
    log_dirs = [
        PROJECT_ROOT / "log" / "experiments",
        PROJECT_ROOT / "log" / "experiments" / "old",
    ]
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


def _record_is_success(rec: dict[str, Any]) -> bool:
    output = rec.get("output") or {}
    return (output.get("status") or rec.get("status")) == "success"


def _record_has_prediction(rec: dict[str, Any]) -> bool:
    output = rec.get("output") or {}
    predicted = (
        output.get("predicted_sql")
        or output.get("final_answer_sql")
        or rec.get("predicted_sql")
    )
    return bool(predicted and (not isinstance(predicted, str) or predicted.strip()))


# ── Table builders ─────────────────────────────────────────────


CellKey = tuple[str, str, str, str]  # (dataset, strategy, model, difficulty)


def build_accuracy_table(
    records: list[dict[str, Any]],
    difficulty_maps: dict[str, dict[str, str]],
) -> dict[CellKey, dict[str, int]]:
    table: dict[CellKey, dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})

    for rec in records:
        ds, strat, model, sid = (
            rec.get("dataset", ""),
            rec.get("strategy", ""),
            rec.get("model", ""),
            rec.get("sample_id", ""),
        )
        diff_map = difficulty_maps.get(ds, {})
        difficulty = diff_map.get(sid, rec.get("difficulty", "unknown"))

        em = _has_execution_match(rec)
        if em is not None:
            is_correct = em
        else:
            if not _record_is_success(rec) or not _record_has_prediction(rec):
                is_correct = False
            else:
                continue  # unknown outcome, skip

        key = (ds, strat, model, difficulty)
        table[key]["total"] += 1
        if is_correct:
            table[key]["correct"] += 1

    return dict(table)


def _backfill_evaluation(records: list[dict[str, Any]]) -> int:
    """Compute execution_match on the fly for records that are missing it.

    Returns the number of records backfilled.
    """
    resolver = HistoricalLogErrorResolver("config.yaml", "path.yaml")
    backfilled = 0
    for rec in records:
        em = _has_execution_match(rec)
        if em is not None:
            continue
        if not _record_is_success(rec) or not _record_has_prediction(rec):
            continue
        ds = rec.get("dataset", "")
        evaluation = resolver.get_or_compute_evaluation(rec, dataset_hint=ds)
        if evaluation.get("execution_match") is not None:
            backfilled += 1
    return backfilled


# ── Accuracy / ELO helpers ─────────────────────────────────────


def _accuracy(table: dict, ds: str, strat: str, model: str, diff: str) -> float | None:
    entry = table.get((ds, strat, model, diff))
    if entry is None or entry["total"] < MIN_CELL_SAMPLES:
        return None
    return entry["correct"] / entry["total"] * 100.0


def _elo(table: dict, ds: str, strat: str, model: str, diff: str) -> float | None:
    acc = _accuracy(table, ds, strat, model, diff)
    return _acc_to_elo(acc) if acc is not None else None


def _accuracy_multi(table: dict, ds: str, strat: str, model: str, diffs: list[str]) -> float | None:
    correct = total = 0
    for d in diffs:
        entry = table.get((ds, strat, model, d))
        if entry:
            correct += entry["correct"]
            total += entry["total"]
    if total < MIN_CELL_SAMPLES:
        return None
    return correct / total * 100.0


def _elo_multi(table: dict, ds: str, strat: str, model: str, diffs: list[str]) -> float | None:
    acc = _accuracy_multi(table, ds, strat, model, diffs)
    return _acc_to_elo(acc) if acc is not None else None


def _save_fig(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path.relative_to(PROJECT_ROOT)}")


# ── Chart 1 & 2: Difficulty gradient (ELO) ────────────────────


def plot_difficulty_gradient_elo(
    table: dict,
    dataset: str,
    diff_order: list[str],
    models: list[str],
    strategy: str,
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5.5))
    x = np.arange(len(diff_order))

    all_elos: list[float] = []

    for model in models:
        elos = [_elo(table, dataset, strategy, model, d) for d in diff_order]
        valid = [e for e in elos if e is not None]
        if len(valid) < 2:
            continue

        label = _model_label(model)
        color = MODEL_COLORS.get(model, "#999")
        marker = MODEL_MARKERS.get(model, "o")

        xs_v = [x[i] for i, e in enumerate(elos) if e is not None]
        ys_v = [e for e in elos if e is not None]
        all_elos.extend(ys_v)

        ax.plot(xs_v, ys_v, color=color, marker=marker, markersize=8, linewidth=2.2, label=label)
        for xi, yi in zip(xs_v, ys_v):
            ax.annotate(f"{yi:.0f}", (xi, yi), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8, color=color)

    ds_upper = dataset.upper()
    strat_label = _strategy_label(strategy)
    ax.set_title(f"{ds_upper} - {strat_label}: Performance ELO vs Difficulty")
    ax.set_xlabel("Difficulty")
    ax.set_ylabel("Performance ELO")
    ax.set_xticks(x)
    ax.set_xticklabels([d.capitalize() for d in diff_order])
    if all_elos:
        lo = min(all_elos)
        hi = max(all_elos)
        margin = max((hi - lo) * 0.15, 30)
        ax.set_ylim(lo - margin, hi + margin)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="lower left")

    _save_fig(fig, output_path)


# ── Chart 3: Extra battlefield bar (ELO) ──────────────────────


def plot_extra_all_strategies_elo(
    table: dict,
    output_path: Path,
) -> None:
    combos: dict[str, dict[str, float]] = defaultdict(dict)
    for (ds, strat, model, diff), entry in table.items():
        if ds != "spider" or diff != "extra" or entry["total"] < MIN_CELL_SAMPLES:
            continue
        combos[strat][model] = _acc_to_elo(entry["correct"] / entry["total"] * 100.0)

    strat_order = sorted(combos.keys(), key=lambda s: -np.mean(list(combos[s].values())))
    all_models_set: set[str] = set()
    for v in combos.values():
        all_models_set.update(v.keys())
    ref = list(MODEL_COLORS.keys())
    all_models = sorted(all_models_set, key=lambda m: ref.index(m) if m in ref else 99)

    n_strat, n_model = len(strat_order), len(all_models)
    if n_strat == 0:
        return

    bar_width = 0.75 / n_model
    x = np.arange(n_strat)

    fig, ax = plt.subplots(figsize=(max(12, n_strat * 1.5), 6.5))

    all_vals: list[float] = []
    for mi, model in enumerate(all_models):
        offsets = x + (mi - (n_model - 1) / 2) * bar_width
        heights = [combos[s].get(model, 0) for s in strat_order]
        all_vals.extend(h for h in heights if h > 0)
        bars = ax.bar(
            offsets, heights, width=bar_width * 0.92,
            color=MODEL_COLORS.get(model, "#999"),
            edgecolor="white", linewidth=0.5,
            label=_model_label(model),
        )
        for bar, h in zip(bars, heights):
            if h > 0:
                ax.text(bar.get_x() + bar.get_width() / 2, h + 2,
                        f"{h:.0f}", ha="center", va="bottom", fontsize=7)

    ax.set_title("Spider Extra (166) - Performance ELO by Strategy x Model")
    ax.set_xlabel("Strategy")
    ax.set_ylabel("Performance ELO")
    ax.set_xticks(x)
    ax.set_xticklabels([_strategy_label(s) for s in strat_order], rotation=15, ha="right")
    if all_vals:
        ax.set_ylim(min(all_vals) - 40, max(all_vals) + 40)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", fontsize=8, ncol=2)

    _save_fig(fig, output_path)


# ── Chart 4: Extra heatmap (ELO) ──────────────────────────────


def plot_extra_heatmap_elo(
    table: dict,
    output_path: Path,
) -> None:
    combos: dict[str, dict[str, float]] = defaultdict(dict)
    for (ds, strat, model, diff), entry in table.items():
        if ds != "spider" or diff != "extra" or entry["total"] < MIN_CELL_SAMPLES:
            continue
        combos[strat][model] = _acc_to_elo(entry["correct"] / entry["total"] * 100.0)

    strat_order = sorted(combos.keys(), key=lambda s: -np.mean(list(combos[s].values())))
    all_models_set: set[str] = set()
    for v in combos.values():
        all_models_set.update(v.keys())
    ref = list(MODEL_COLORS.keys())
    model_order = sorted(all_models_set, key=lambda m: ref.index(m) if m in ref else 99)

    if not strat_order or not model_order:
        return

    matrix = np.full((len(strat_order), len(model_order)), np.nan)
    for ri, strat in enumerate(strat_order):
        for ci, model in enumerate(model_order):
            v = combos[strat].get(model)
            if v is not None:
                matrix[ri, ci] = v

    vmin = np.nanmin(matrix) - 20 if not np.all(np.isnan(matrix)) else 1100
    vmax = np.nanmax(matrix) + 20 if not np.all(np.isnan(matrix)) else 1500

    fig, ax = plt.subplots(figsize=(max(8, len(model_order) * 1.6), max(5, len(strat_order) * 0.8)))
    im = ax.imshow(np.ma.masked_invalid(matrix), cmap="YlGnBu", vmin=vmin, vmax=vmax, aspect="auto")

    ax.set_xticks(np.arange(len(model_order)))
    ax.set_xticklabels([_model_label(m) for m in model_order], rotation=25, ha="right")
    ax.set_yticks(np.arange(len(strat_order)))
    ax.set_yticklabels([_strategy_label(s) for s in strat_order])

    mid = (vmin + vmax) / 2
    for ri in range(len(strat_order)):
        for ci in range(len(model_order)):
            v = matrix[ri, ci]
            if np.isnan(v):
                ax.text(ci, ri, "-", ha="center", va="center", color="#98a2b3")
            else:
                color = "#101828" if v < mid else "white"
                ax.text(ci, ri, f"{v:.0f}", ha="center", va="center",
                        fontsize=10, color=color, fontweight="bold")

    cb = fig.colorbar(im, ax=ax)
    cb.set_label("Performance ELO")
    ax.set_title("Spider Extra (166) - Strategy x Model Performance ELO")
    _save_fig(fig, output_path)


# ── Chart 5: Strategy gain (pp - keep as diff metric) ─────────


def plot_strategy_gain_interaction(
    table: dict,
    output_path: Path,
) -> None:
    diff_order = SPIDER_DIFF_ORDER
    gain_strategies = ["workflow", "agent_heuristic"]
    baseline = "baseline_direct"

    fig, ax = plt.subplots(figsize=(8, 5.5))
    x = np.arange(len(diff_order))

    for strat in gain_strategies:
        gains = []
        for d in diff_order:
            base_accs, strat_accs = [], []
            for model in SPIDER_A_MODELS:
                ba = _accuracy(table, "spider", baseline, model, d)
                sa = _accuracy(table, "spider", strat, model, d)
                if ba is not None and sa is not None:
                    base_accs.append(ba)
                    strat_accs.append(sa)
            if base_accs and strat_accs:
                gains.append(np.mean(strat_accs) - np.mean(base_accs))
            else:
                gains.append(None)

        xs_v = [x[i] for i, g in enumerate(gains) if g is not None]
        ys_v = [g for g in gains if g is not None]

        color = STRATEGY_COLOR_MAP.get(strat, "#999")
        label = _strategy_label(strat)
        ax.plot(xs_v, ys_v, color=color, marker="o", markersize=9,
                linewidth=2.5, label=f"{label} - Direct")
        for xi, yi in zip(xs_v, ys_v):
            sign = "+" if yi >= 0 else ""
            ax.annotate(f"{sign}{yi:.1f}pp", (xi, yi), textcoords="offset points",
                        xytext=(0, 10), ha="center", fontsize=9, color=color)

    ax.axhline(0, color="#667085", linestyle="--", linewidth=1)
    ax.set_title("Spider - Strategy Gain vs Difficulty (vs Direct, model avg)")
    ax.set_xlabel("Difficulty")
    ax.set_ylabel("Accuracy gain (pp)")
    ax.set_xticks(x)
    ax.set_xticklabels([d.capitalize() for d in diff_order])
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    _save_fig(fig, output_path)


# ── Chart 6: DeepSeek vs Gemini (ELO) ─────────────────────────


def plot_deepseek_vs_gemini_elo(
    table: dict,
    output_path: Path,
) -> None:
    datasets = ["bird", "cosql"]
    diff_maps = {"bird": BIRD_DIFF_ORDER, "cosql": ["unknown"]}
    models = BIRD_COSQL_A_MODELS
    strategies = CORE_STRATEGIES

    fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

    all_elos: list[float] = []
    for ax, ds in zip(axes, datasets):
        n_strat, n_model = len(strategies), len(models)
        bar_width = 0.7 / n_model
        x = np.arange(n_strat)

        for mi, model in enumerate(models):
            offsets = x + (mi - (n_model - 1) / 2) * bar_width
            heights = []
            for strat in strategies:
                e = _elo_multi(table, ds, strat, model, diff_maps[ds])
                heights.append(e if e is not None else 0)

            all_elos.extend(h for h in heights if h > 0)
            bars = ax.bar(
                offsets, heights, width=bar_width * 0.9,
                color=MODEL_COLORS.get(model, "#999"),
                edgecolor="white", linewidth=0.5,
                label=_model_label(model) if ds == datasets[0] else None,
            )
            for bar, h in zip(bars, heights):
                if h > 0:
                    ax.text(bar.get_x() + bar.get_width() / 2, h + 2,
                            f"{h:.0f}", ha="center", va="bottom", fontsize=8)

        ax.set_title(ds.upper())
        ax.set_xlabel("Strategy")
        ax.set_xticks(x)
        ax.set_xticklabels([_strategy_label(s) for s in strategies])
        ax.grid(axis="y", linestyle="--", alpha=0.3)
        ax.set_axisbelow(True)

    if all_elos:
        lo, hi = min(all_elos), max(all_elos)
        margin = max((hi - lo) * 0.15, 30)
        for ax in axes:
            ax.set_ylim(lo - margin, hi + margin)

    axes[0].set_ylabel("Performance ELO")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("DeepSeek vs Gemini - BIRD & CoSQL Performance ELO", fontsize=13, fontweight="bold")
    _save_fig(fig, output_path)


# ── Main ──────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="report/charts/difficulty_analysis")
    args = parser.parse_args()

    output_dir = PROJECT_ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output: {output_dir.relative_to(PROJECT_ROOT)}")

    print("Loading difficulty maps...")
    spider_diff = _load_spider_difficulty_map()
    bird_diff = _load_bird_difficulty_map()
    diff_maps = {"spider": spider_diff, "bird": bird_diff}

    print("Scanning experiment logs...")
    records = _scan_logs()
    print(f"  {len(records)} unique records")

    print("Backfilling missing evaluations...")
    n_backfilled = _backfill_evaluation(records)
    print(f"  backfilled {n_backfilled} records")

    print("Building tables...")
    acc_table = build_accuracy_table(records, diff_maps)
    print(f"  accuracy: {len(acc_table)} cells")

    # Data quality report
    print("\n=== Data Quality ===")
    for (ds, strat, model, diff), entry in sorted(acc_table.items()):
        if entry["total"] < MIN_CELL_SAMPLES and entry["total"] > 0:
            print(f"  WARN low sample: {ds}/{strat}/{_model_label(model)}/{diff} = {entry['total']} samples")

    # Chart 1
    print("\n--- Chart 1: Spider ELO Gradient ---")
    for strat in CORE_STRATEGIES:
        plot_difficulty_gradient_elo(
            acc_table, "spider", SPIDER_DIFF_ORDER, SPIDER_A_MODELS, strat,
            output_dir / f"spider_elo_gradient_{strat}.png",
        )

    # Chart 2
    print("\n--- Chart 2: BIRD ELO Gradient ---")
    for strat in CORE_STRATEGIES:
        plot_difficulty_gradient_elo(
            acc_table, "bird", BIRD_DIFF_ORDER, BIRD_COSQL_A_MODELS, strat,
            output_dir / f"bird_elo_gradient_{strat}.png",
        )

    # Chart 3
    print("\n--- Chart 3: Spider Extra ELO Bar ---")
    plot_extra_all_strategies_elo(acc_table, output_dir / "spider_extra_elo_bar.png")

    # Chart 4
    print("\n--- Chart 4: Spider Extra ELO Heatmap ---")
    plot_extra_heatmap_elo(acc_table, output_dir / "spider_extra_elo_heatmap.png")

    # Chart 5
    print("\n--- Chart 5: Strategy Gain ---")
    plot_strategy_gain_interaction(acc_table, output_dir / "spider_strategy_gain_interaction.png")

    # Chart 6
    print("\n--- Chart 6: DeepSeek vs Gemini ELO ---")
    plot_deepseek_vs_gemini_elo(acc_table, output_dir / "deepseek_vs_gemini_elo.png")

    print(f"\nDone! Charts saved to {output_dir.relative_to(PROJECT_ROOT)}/")


if __name__ == "__main__":
    main()
