from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")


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
    available = {font.name for font in fm.fontManager.ttflist}
    for name in candidates:
        if name in available:
            matplotlib.rcParams["font.sans-serif"] = [name, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return


_setup_cjk_font()

import matplotlib.pyplot as plt

from src.data_loader.factory import DataLoaderFactory


DIFFICULTY_ORDER = ["extra", "hard", "medium", "easy", "unknown"]
DIFFICULTY_LABELS = {
    "extra": "Extra",
    "hard": "Hard",
    "medium": "Medium",
    "easy": "Easy",
    "unknown": "Unknown",
}
DIFFICULTY_RANK = {name: idx for idx, name in enumerate(DIFFICULTY_ORDER)}

ERROR_FAMILY_ORDER = [
    "连接",
    "过滤",
    "列引用",
    "逻辑",
    "分组",
    "聚合",
    "去重/集合",
    "结构",
    "评估/数据",
    "其他",
]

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

STRATEGY_ORDER = [
    "agent_heuristic",
    "workflow",
    "baseline_direct",
]
STRATEGY_LABELS = {
    "agent_heuristic": "Agent",
    "workflow": "工作流",
    "baseline_direct": "直接",
}
STRATEGY_COLORS = {
    "agent_heuristic": "#2b79b3",
    "workflow": "#ff7f0e",
    "baseline_direct": "#2ca02c",
}

MODEL_ORDER = [
    "gemini-2.0-flash-lite",
    "gemini-2.5-flash-lite",
    "gemini-3.1-flash-lite-preview",
    "LongCat-Flash-Lite",
]
MODEL_LABELS = {
    "gemini-2.0-flash-lite": "Gemini 2.0 Flash-Lite",
    "gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite",
    "gemini-3.1-flash-lite-preview": "Gemini 3.1 Flash-Lite",
    "LongCat-Flash-Lite": "LongCat Flash-Lite",
}
MODEL_COLORS = {
    "gemini-2.0-flash-lite": "#2b79b3",
    "gemini-2.5-flash-lite": "#ff7f0e",
    "gemini-3.1-flash-lite-preview": "#2ca02c",
    "LongCat-Flash-Lite": "#d62728",
}


def combo_key(model: Any, strategy: Any, sample_id: Any) -> tuple[str, str, str]:
    return (str(model or ""), str(strategy or ""), str(sample_id or ""))


def load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def build_full_dataset_config(config: dict[str, Any]) -> dict[str, Any]:
    effective_config = dict(config)
    sampling_override = dict(effective_config.get("sampling", {}))
    sampling_override["enabled"] = False
    sampling_override["n_per_difficulty"] = None
    sampling_override["difficulties"] = None
    effective_config["sampling"] = sampling_override
    return effective_config


def load_sample_difficulties(
    datasets: set[str],
    config_path: str,
    path_config_path: str,
) -> dict[tuple[str, str], str]:
    config = build_full_dataset_config(load_yaml(config_path))
    path_config = load_yaml(path_config_path)

    difficulty_map: dict[tuple[str, str], str] = {}
    for dataset in datasets:
        bundle = DataLoaderFactory.load_dataset(
            dataset,
            path_config,
            config,
            apply_sampling=False,
        )
        for sample in bundle.samples:
            difficulty_map[(dataset, sample.sample_id)] = sample.difficulty or "unknown"
    return difficulty_map


def select_error_label(row: dict[str, Any]) -> str:
    labels = row.get("canonical_primary_failure_modes") or []
    if isinstance(labels, list):
        for label in labels:
            text = str(label).strip()
            if text:
                return text

    status = str(row.get("analysis_status") or row.get("status") or "").strip()
    if status == "missing_reflection_explanation":
        return "Missing Reflection Explanation"
    if status == "llm_error":
        return "Analysis LLM Error"
    return "Uncategorized"


def map_error_to_family(label: str) -> str:
    normalized = (label or "").strip().lower().replace("_", " ")
    compact = normalized.replace("-", " ")

    if any(token in compact for token in ["evaluation", "gold", "dataset", "data issue", "criteria"]):
        return "评估/数据"
    if any(token in compact for token in ["except", "intersect", "union", "distinct", "duplicate", "dedup", "inclusion", "exclusion"]):
        return "去重/集合"
    if any(token in compact for token in ["join", "alias", "table reference", "table join", "bridge table", "source table", "missing table", "table alias"]):
        return "连接"
    if any(token in compact for token in ["filter", "condition", "where", "boundary", "case sensitivity", "casing", "literal", "match", "official language", "state representation", "trim"]):
        return "过滤"
    if any(token in compact for token in ["column", "projection", "select field", "select columns", "missing column", "wrong column", "column order", "projected entity", "projection shape"]):
        return "列引用"
    if any(token in compact for token in ["group by", "grouping", "grouped by"]):
        return "分组"
    if any(token in compact for token in ["aggregation", "aggregate", "count", "sum", "avg", "min", "max", "youngest", "most popular"]):
        return "聚合"
    if any(token in compact for token in ["syntax", "sql structure", "structure", "incomplete sql", "clause", "casting", "order by", "subquery", "having"]):
        return "结构"
    if any(token in compact for token in ["logic", "misinterpret", "complexity", "confusion", "wrong approach", "query logic"]):
        return "逻辑"
    return "其他"


def build_ranked_rows(
    report_paths: list[str],
    backfill_path: str,
    config_path: str,
    path_config_path: str,
    analysis_input_path: str | None = None,
    stack_by: str = "error_family",
) -> list[dict[str, Any]]:
    attempts_by_sample: Counter[str] = Counter()
    errors_by_sample: Counter[str] = Counter()
    stack_errors_by_sample: dict[str, Counter[str]] = defaultdict(Counter)
    sample_dataset: dict[str, str] = {}
    seen_runs: set[tuple[str, str, str]] = set()
    valid_runs: set[tuple[str, str, str]] = set()

    datasets: set[str] = set()
    for report_path_str in report_paths:
        report_path = Path(report_path_str)
        report = json.loads(report_path.read_text(encoding="utf-8"))
        for entry in report:
            dataset = str(entry.get("dataset") or "").strip()
            if dataset:
                datasets.add(dataset)

            log_path = Path(entry["log_path"])
            if not log_path.is_absolute():
                log_path = Path.cwd() / log_path
            if not log_path.exists():
                continue

            with log_path.open("r", encoding="utf-8") as handle:
                for line in handle:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    output = row.get("output") or {}
                    predicted_sql = (output.get("predicted_sql") or row.get("predicted_sql") or "").strip()
                    status = output.get("status", row.get("status"))
                    sample_id = str(row.get("sample_id") or "").strip()
                    if not sample_id or not predicted_sql or status != "success":
                        continue

                    run_key = combo_key(row.get("model"), row.get("strategy"), sample_id)
                    if run_key in seen_runs:
                        continue
                    seen_runs.add(run_key)
                    valid_runs.add(run_key)
                    attempts_by_sample[sample_id] += 1
                    sample_dataset[sample_id] = dataset or str(row.get("dataset") or "").strip()

    difficulty_map = load_sample_difficulties(datasets, config_path, path_config_path)

    family_by_run: dict[tuple[str, str, str], str] = {}
    if analysis_input_path:
        for line in Path(analysis_input_path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            run_key = combo_key(row.get("model"), row.get("strategy"), row.get("sample_id"))
            if run_key not in valid_runs:
                continue
            family_by_run[run_key] = map_error_to_family(select_error_label(row))

    for line in Path(backfill_path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        sample_id = str(row.get("sample_id") or "").strip()
        if not sample_id:
            continue

        run_key = combo_key(row.get("model"), row.get("strategy"), sample_id)
        if run_key not in valid_runs:
            continue

        errors_by_sample[sample_id] += 1

        if stack_by == "error_family":
            key = family_by_run.get(run_key, "其他")
        elif stack_by == "strategy":
            key = str(row.get("strategy") or "").strip()
        elif stack_by == "model":
            key = str(row.get("model") or "").strip()
        else:
            raise ValueError(f"Unsupported stack_by: {stack_by}")

        stack_errors_by_sample[sample_id][key] += 1

    rows: list[dict[str, Any]] = []
    for sample_id, attempts in attempts_by_sample.items():
        dataset = sample_dataset.get(sample_id, "")
        difficulty = difficulty_map.get((dataset, sample_id), "unknown")
        errors = errors_by_sample.get(sample_id, 0)
        rates = {
            key: count / attempts
            for key, count in stack_errors_by_sample[sample_id].items()
            if count > 0
        }
        rows.append(
            {
                "sample_id": sample_id,
                "dataset": dataset,
                "difficulty": difficulty,
                "difficulty_rank": DIFFICULTY_RANK.get(difficulty, DIFFICULTY_RANK["unknown"]),
                "attempts": attempts,
                "errors": errors,
                "error_rate": errors / attempts if attempts else 0.0,
                "stack_error_rates": rates,
            }
        )

    rows.sort(
        key=lambda item: (
            item["difficulty_rank"],
            -item["error_rate"],
            -item["errors"],
            -item["attempts"],
            item["sample_id"],
        )
    )
    return rows


def get_stack_config(stack_by: str) -> tuple[list[str], dict[str, str], dict[str, str], str, str]:
    if stack_by == "error_family":
        return (
            ERROR_FAMILY_ORDER,
            {name: name for name in ERROR_FAMILY_ORDER},
            ERROR_FAMILY_COLORS,
            "样本错误率排序图（按错误类型叠加）",
            "柱体内部颜色表示不同错误类型对总错误率的贡献",
        )
    if stack_by == "strategy":
        return (
            STRATEGY_ORDER,
            STRATEGY_LABELS,
            STRATEGY_COLORS,
            "样本错误率排序图（按策略叠加）",
            "柱体内部颜色表示不同策略对总错误率的贡献",
        )
    if stack_by == "model":
        return (
            MODEL_ORDER,
            MODEL_LABELS,
            MODEL_COLORS,
            "样本错误率排序图（按模型叠加）",
            "柱体内部颜色表示不同模型对总错误率的贡献",
        )
    raise ValueError(f"Unsupported stack_by: {stack_by}")


def _draw_difficulty_separators(ax: Any, rows: list[dict[str, Any]]) -> None:
    last_difficulty = None
    boundaries: list[tuple[int, str, int]] = []
    start_idx = 0

    for idx, row in enumerate(rows):
        difficulty = row["difficulty"]
        if last_difficulty is None:
            last_difficulty = difficulty
            start_idx = idx
            continue
        if difficulty != last_difficulty:
            boundaries.append((start_idx, last_difficulty, idx - 1))
            ax.axvline(idx - 0.5, color="#666666", linestyle="--", linewidth=0.8, alpha=0.55)
            start_idx = idx
            last_difficulty = difficulty

    if rows:
        boundaries.append((start_idx, rows[-1]["difficulty"], len(rows) - 1))

    for start, difficulty, end in boundaries:
        center = (start + end) / 2
        ax.text(
            center,
            101.5,
            DIFFICULTY_LABELS.get(difficulty, difficulty),
            ha="center",
            va="bottom",
            fontsize=9,
            color="#444444",
        )


def plot_ranked_error_rates(rows: list[dict[str, Any]], output_path: Path, stack_by: str) -> None:
    if not rows:
        raise ValueError("No sample rows available for plotting.")

    order, labels, colors, title, subtitle = get_stack_config(stack_by)
    sample_ids = [row["sample_id"] for row in rows]
    x = np.arange(len(rows))

    fig_width = max(18, len(rows) * 0.16)
    fig, ax = plt.subplots(figsize=(fig_width, 7.8))

    bottoms = np.zeros(len(rows))
    dynamic_keys = [key for key in order if any(row["stack_error_rates"].get(key, 0.0) > 0 for row in rows)]
    extra_keys = sorted(
        {
            key
            for row in rows
            for key in row["stack_error_rates"].keys()
            if key not in order
        }
    )
    for key in dynamic_keys + extra_keys:
        heights = [row["stack_error_rates"].get(key, 0.0) * 100.0 for row in rows]
        if not any(height > 0 for height in heights):
            continue
        ax.bar(
            x,
            heights,
            width=0.85,
            bottom=bottoms,
            color=colors.get(key, "#999999"),
            edgecolor="white",
            linewidth=0.25,
            label=labels.get(key, key),
        )
        bottoms += np.array(heights)

    ax.axhline(70, color="#d62728", linestyle="--", linewidth=1.2, label="70% 阈值")
    ax.axhline(50, color="#ff7f0e", linestyle=":", linewidth=1.0, label="50% 阈值")

    ax.set_title(title)
    ax.set_xlabel("样本编号")
    ax.set_ylabel("错误率 (%)")
    ax.set_ylim(0, 106)
    ax.set_xlim(-0.8, len(rows) - 0.2)
    ax.set_xticks(x)
    ax.set_xticklabels(sample_ids, rotation=90, fontsize=7)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    _draw_difficulty_separators(ax, rows)
    ax.legend(frameon=False, loc="upper right")

    fig.text(
        0.5,
        0.98,
        f"按难度优先排序（Extra→Hard→Medium→Easy），再按样本错误率降序；{subtitle}",
        ha="center",
        va="top",
        fontsize=10,
        color="#444444",
    )

    fig.tight_layout(rect=(0.02, 0.08, 0.995, 0.94))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)