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
from matplotlib.patches import Patch

from src.data_loader.factory import DataLoaderFactory
from src.scripts.historical_log_error_support import HistoricalLogErrorResolver, iter_latest_log_records
from src.scripts.reporting_common import STRATEGY_COLOR_MAP, STRATEGY_DISPLAY_NAMES


DIFFICULTY_ORDER = ["extra", "hard", "medium", "easy", "unknown"]
DIFFICULTY_LABELS = {
    "extra": "Extra",
    "hard": "Hard",
    "medium": "Medium",
    "easy": "Easy",
    "unknown": "Unknown",
}
DIFFICULTY_RANK = {name: idx for idx, name in enumerate(DIFFICULTY_ORDER)}

DATASET_ORDER = ["spider", "bird", "cosql", "spider2"]
DATASET_LABELS = {
    "spider": "Spider",
    "bird": "BIRD",
    "cosql": "CoSQL",
    "spider2": "Spider 2.0",
}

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
    "sql_construction_or_execution": "SQL构造/执行问题",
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
MECHANISM_ALIASES = {
    "reasoning failure": "reasoning_failure",
    "reasoning_failure": "reasoning_failure",
    "推理失败": "reasoning_failure",
    "insufficient information": "insufficient_information",
    "information gap": "insufficient_information",
    "missing information": "insufficient_information",
    "insufficient_information": "insufficient_information",
    "信息不足": "insufficient_information",
    "sql construction or execution": "sql_construction_or_execution",
    "sql_construction_or_execution": "sql_construction_or_execution",
    "sql构造或执行问题": "sql_construction_or_execution",
    "sql构造/执行问题": "sql_construction_or_execution",
    "evaluation or annotation issue": "evaluation_or_annotation_issue",
    "evaluation_or_annotation_issue": "evaluation_or_annotation_issue",
    "评估或标注口径问题": "evaluation_or_annotation_issue",
    "评估/标注口径问题": "evaluation_or_annotation_issue",
    "other or unclear": "other_or_unclear",
    "other_or_unclear": "other_or_unclear",
    "其他": "other_or_unclear",
    "其他/不确定": "other_or_unclear",
}

STRATEGY_ORDER = [
    "baseline_direct",
    "baseline_fewshot",
    "baseline_fewshot_pro",
    "baseline_cot",
    "self_correction",
    "workflow",
    "agent_heuristic",
    "agent_multi_role",
    "framework_vanna",
]
STRATEGY_LABELS = {
    "baseline_direct": STRATEGY_DISPLAY_NAMES.get("baseline_direct", "Direct"),
    "baseline_fewshot": STRATEGY_DISPLAY_NAMES.get("baseline_fewshot", "Few-shot"),
    "baseline_fewshot_pro": STRATEGY_DISPLAY_NAMES.get("baseline_fewshot_pro", "Few-shot Pro"),
    "baseline_cot": "思维链",
    "self_correction": STRATEGY_DISPLAY_NAMES.get("self_correction", "Self-Correction"),
    "workflow": STRATEGY_DISPLAY_NAMES.get("workflow", "Workflow"),
    "agent_heuristic": STRATEGY_DISPLAY_NAMES.get("agent_heuristic", "Agent"),
    "agent_multi_role": STRATEGY_DISPLAY_NAMES.get("agent_multi_role", "Multi-Role Agent"),
    "framework_vanna": STRATEGY_DISPLAY_NAMES.get("framework_vanna", "Vanna"),
}
STRATEGY_COLORS = {
    "baseline_direct": STRATEGY_COLOR_MAP.get("baseline_direct", "#155eef"),
    "baseline_fewshot": STRATEGY_COLOR_MAP.get("baseline_fewshot", "#06aed5"),
    "baseline_fewshot_pro": STRATEGY_COLOR_MAP.get("baseline_fewshot_pro", "#7c3aed"),
    "baseline_cot": "#667085",
    "self_correction": STRATEGY_COLOR_MAP.get("self_correction", "#dc6803"),
    "workflow": STRATEGY_COLOR_MAP.get("workflow", "#039855"),
    "agent_heuristic": STRATEGY_COLOR_MAP.get("agent_heuristic", "#c4320a"),
    "agent_multi_role": STRATEGY_COLOR_MAP.get("agent_multi_role", "#7a271a"),
    "framework_vanna": STRATEGY_COLOR_MAP.get("framework_vanna", "#344054"),
}

MODEL_ORDER = [
    "LongCat-Flash-Lite",
    "LongCat-Flash-Chat",
    "LongCat-Flash-Thinking",
    "LongCat-Flash-Thinking-2601",
    "deepseek-chat",
    "deepseek-v3.2",
    "gpt-4o-mini",
    "gemini-2.0-flash-lite",
    "gemini-2.0-flash",
    "gemini-2.5-flash-lite",
    "gemini-3-flash-preview",
    "gemini-3-pro-preview",
    "gemini-3.1-flash-lite-preview",
    "gemini-3.1-pro-preview",
]
MODEL_LABELS = {
    "LongCat-Flash-Lite": "LongCat Flash-Lite",
    "LongCat-Flash-Chat": "LongCat Flash-Chat",
    "LongCat-Flash-Thinking": "LongCat Flash-Thinking",
    "LongCat-Flash-Thinking-2601": "LongCat Flash-Thinking-2601",
    "deepseek-chat": "DeepSeek Chat",
    "deepseek-v3.2": "DeepSeek V3.2",
    "gpt-4o-mini": "GPT-4o-mini",
    "gemini-2.0-flash-lite": "Gemini 2.0 Flash-Lite",
    "gemini-2.0-flash": "Gemini 2.0 Flash",
    "gemini-2.5-flash-lite": "Gemini 2.5 Flash-Lite",
    "gemini-3-flash-preview": "Gemini 3 Flash",
    "gemini-3-pro-preview": "Gemini 3 Pro",
    "gemini-3.1-flash-lite-preview": "Gemini 3.1 Flash-Lite",
    "gemini-3.1-pro-preview": "Gemini 3.1 Pro",
}
MODEL_COLORS = {
    "LongCat-Flash-Lite": "#d62728",
    "LongCat-Flash-Chat": "#b24a4a",
    "LongCat-Flash-Thinking": "#8c1d1d",
    "LongCat-Flash-Thinking-2601": "#6b1212",
    "deepseek-chat": "#9467bd",
    "deepseek-v3.2": "#7b52ad",
    "gpt-4o-mini": "#8c564b",
    "gemini-2.0-flash-lite": "#2b79b3",
    "gemini-2.0-flash": "#4c8fc0",
    "gemini-2.5-flash-lite": "#ff7f0e",
    "gemini-3-flash-preview": "#1f9d55",
    "gemini-3-pro-preview": "#178f4c",
    "gemini-3.1-flash-lite-preview": "#2ca02c",
    "gemini-3.1-pro-preview": "#127a20",
}
MODEL_RANK = {name: idx for idx, name in enumerate(MODEL_ORDER)}


def dataset_sort_key(dataset: str) -> tuple[int, str]:
    return (DATASET_ORDER.index(dataset) if dataset in DATASET_ORDER else len(DATASET_ORDER), dataset)


def _get_present_model_order(rows: list[dict[str, Any]]) -> list[str]:
    present_models: set[str] = set()
    for row in rows:
        for key in row.get("stack_error_rates", {}).keys():
            if "::" in key:
                model, _strategy = key.split("::", 1)
                present_models.add(model)
            else:
                present_models.add(key)
    known = [model for model in MODEL_ORDER if model in present_models]
    extras = sorted(present_models - set(known))
    return known + extras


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

    if any(
        token in compact
        for token in [
            "evaluation criteria",
            "evaluation error",
            "data issue",
            "dataset issue",
            "annotation issue",
            "gold answer is wrong",
            "gold sql is wrong",
            "gold result is wrong",
            "functionally equivalent",
            "functionally identical",
            "same result",
            "same data",
            "same answer",
            "same rows",
            "actually correct",
            "query is correct",
            "predicted sql is correct",
            "matches the gold",
            "should execute successfully",
            "evaluation mismatch",
            "annotation mismatch",
            "gold annotation",
            "gold query",
        ]
    ):
        return "评估/数据"
    if any(
        token in compact
        for token in [
            "join",
            "alias",
            "table reference",
            "table join",
            "bridge table",
            "source table",
            "missing table",
            "table alias",
            "foreign key",
        ]
    ):
        return "连接"
    if any(
        token in compact
        for token in [
            "filter",
            "condition",
            "where",
            "boundary",
            "case sensitivity",
            "casing",
            "literal",
            "like",
            "wildcard",
            "substring",
            "predicate",
            "comparison",
            "official language",
            "state representation",
            "trim",
        ]
    ):
        return "过滤"
    if any(token in compact for token in ["group by", "grouping", "grouped by"]):
        return "分组"
    if any(
        token in compact
        for token in ["aggregation", "aggregate", "count(", "count(*)", "sum(", "avg(", "min(", "max(", "youngest", "most popular"]
    ):
        return "聚合"
    if any(
        token in compact
        for token in [
            "column",
            "projection",
            "select field",
            "select columns",
            "missing column",
            "wrong column",
            "column order",
            "projected entity",
            "projection shape",
            "all columns",
            "selects both",
            "returns both",
            "extra columns",
        ]
    ):
        return "列引用"
    if any(token in compact for token in ["except", "intersect", "union", "distinct", "duplicate", "dedup", "inclusion", "exclusion"]):
        return "去重/集合"
    if any(
        token in compact
        for token in [
            "syntax",
            "sql structure",
            "structure",
            "incomplete sql",
            "clause",
            "casting",
            " cast ",
            "data type",
            "datatype",
            "order by",
            "subquery",
            "having",
            "execute one statement",
            "multiple statements",
            "timeout",
            "timed out",
            "parse error",
            "json parse",
            "json decode",
            "malformed sql",
            "execution error",
            "database error",
            "sqlite",
            "no such table",
            "no such column",
            "ambiguous column",
            "no sql generated",
            "failed to generate sql",
            "tool call",
        ]
    ):
        return "结构"
    if any(token in compact for token in ["logic", "misinterpret", "complexity", "confusion", "wrong approach", "query logic"]):
        return "逻辑"
    return "其他"


def normalize_mechanism_label(label: str) -> str:
    normalized = str(label or "").strip().lower().replace("-", "_")
    normalized = "_".join(part for part in normalized.split())
    return MECHANISM_ALIASES.get(normalized) or MECHANISM_ALIASES.get(str(label or "").strip().lower()) or "other_or_unclear"


def extract_mechanism_contributions(row: dict[str, Any]) -> dict[str, float]:
    values = row.get("mechanism_top_levels") or []
    contributions: dict[str, float] = defaultdict(float)

    if isinstance(values, list):
        for item in values:
            if not isinstance(item, dict):
                continue
            label = normalize_mechanism_label(str(item.get("label") or "").strip())
            try:
                weight = float(item.get("weight", 0.0))
            except (TypeError, ValueError):
                weight = 0.0
            if weight > 0:
                contributions[label] += weight

    total = sum(contributions.values())
    if total > 0:
        return {label: weight / total for label, weight in contributions.items()}

    status = str(row.get("analysis_status") or row.get("status") or "").strip()
    if status == "llm_error":
        return {"other_or_unclear": 1.0}
    if status == "missing_reflection_explanation":
        return {"other_or_unclear": 1.0}
    return {"other_or_unclear": 1.0}


def _append_unique_text(values: list[str], seen: set[str], candidate: Any) -> None:
    text = str(candidate or "").strip()
    if not text:
        return
    normalized = text.lower()
    if normalized in seen:
        return
    values.append(text)
    seen.add(normalized)


def collect_record_error_texts(row: dict[str, Any]) -> list[str]:
    output = row.get("output") or {}
    evaluation = output.get("evaluation") or {}
    reflection = output.get("reflection") or row.get("reflection") or {}

    values: list[str] = []
    seen: set[str] = set()

    if isinstance(reflection, dict):
        _append_unique_text(values, seen, reflection.get("explanation"))
        for step in reflection.get("steps") or []:
            if isinstance(step, dict):
                _append_unique_text(values, seen, step.get("explanation"))

    _append_unique_text(values, seen, output.get("error_message"))
    _append_unique_text(values, seen, row.get("error_message"))
    _append_unique_text(values, seen, evaluation.get("error"))
    return values


def infer_error_family_from_record(row: dict[str, Any]) -> str | None:
    for text in collect_record_error_texts(row):
        family = map_error_to_family(text)
        if family != "其他":
            return family
    return None


def build_ranked_rows(
    report_paths: list[str],
    backfill_path: str,
    config_path: str,
    path_config_path: str,
    analysis_input_path: str | None = None,
    stack_by: str = "error_family",
) -> list[dict[str, Any]]:
    error_resolver = HistoricalLogErrorResolver(config_path, path_config_path)
    attempts_by_sample: Counter[str] = Counter()
    errors_by_sample: Counter[str] = Counter()
    stack_errors_by_sample: dict[str, Counter[str]] = defaultdict(Counter)
    sample_dataset: dict[str, str] = {}
    valid_runs: set[tuple[str, str, str]] = set()
    family_by_run: dict[tuple[str, str, str], str] = {}
    mechanism_by_run: dict[tuple[str, str, str], dict[str, float]] = {}
    error_runs: list[tuple[tuple[str, str, str], str]] = []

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

            for row in iter_latest_log_records(log_path):
                sample_id = str(row.get("sample_id") or "").strip()
                if not sample_id:
                    continue

                run_key = combo_key(row.get("model"), row.get("strategy"), sample_id)
                valid_runs.add(run_key)
                attempts_by_sample[sample_id] += 1
                sample_dataset[sample_id] = dataset or str(row.get("dataset") or "").strip()
                if error_resolver.record_has_error(row, dataset or str(row.get("dataset") or "")):
                    log_family = infer_error_family_from_record(row)
                    if log_family:
                        family_by_run[run_key] = log_family
                    errors_by_sample[sample_id] += 1
                    error_runs.append((run_key, sample_id))

    difficulty_map = load_sample_difficulties(datasets, config_path, path_config_path)

    if analysis_input_path:
        for line in Path(analysis_input_path).read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            run_key = combo_key(row.get("model"), row.get("strategy"), row.get("sample_id"))
            if run_key not in valid_runs:
                continue
            if run_key not in family_by_run:
                family_by_run[run_key] = map_error_to_family(select_error_label(row))
            if run_key not in mechanism_by_run:
                mechanism_by_run[run_key] = extract_mechanism_contributions(row)

    if backfill_path and Path(backfill_path).exists():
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
            if run_key not in family_by_run:
                family_by_run[run_key] = map_error_to_family(select_error_label(row))

    for run_key, sample_id in error_runs:
        if stack_by == "error_family":
            key = family_by_run.get(run_key, "其他")
            stack_errors_by_sample[sample_id][key] += 1
        elif stack_by == "mechanism":
            for key, weight in mechanism_by_run.get(run_key, {"other_or_unclear": 1.0}).items():
                stack_errors_by_sample[sample_id][key] += weight
        elif stack_by == "strategy":
            key = run_key[1]
            stack_errors_by_sample[sample_id][key] += 1
        elif stack_by == "model":
            key = run_key[0]
            stack_errors_by_sample[sample_id][key] += 1
        else:
            raise ValueError(f"Unsupported stack_by: {stack_by}")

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


def build_ranked_rows_by_model_section(
    report_paths: list[str],
    backfill_path: str,
    config_path: str,
    path_config_path: str,
) -> list[dict[str, Any]]:
    error_resolver = HistoricalLogErrorResolver(config_path, path_config_path)
    attempts_by_sample: Counter[str] = Counter()
    errors_by_sample: Counter[str] = Counter()
    stack_errors_by_sample: dict[str, Counter[str]] = defaultdict(Counter)
    sample_dataset: dict[str, str] = {}
    model_presence: dict[str, set[str]] = defaultdict(set)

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

            for row in iter_latest_log_records(log_path):
                sample_id = str(row.get("sample_id") or "").strip()
                model = str(row.get("model") or "").strip()
                strategy = str(row.get("strategy") or "").strip()
                if not sample_id or not model or not strategy:
                    continue

                attempts_by_sample[sample_id] += 1
                sample_dataset[sample_id] = dataset or str(row.get("dataset") or "").strip()
                model_presence[sample_id].add(model)
                if error_resolver.record_has_error(row, dataset or str(row.get("dataset") or "")):
                    errors_by_sample[sample_id] += 1
                    stack_errors_by_sample[sample_id][f"{model}::{strategy}"] += 1

    difficulty_map = load_sample_difficulties(datasets, config_path, path_config_path)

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
                "models": sorted(model_presence.get(sample_id, set()), key=lambda value: MODEL_RANK.get(value, len(MODEL_RANK))),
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


def filter_zero_error_rows(rows: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    visible_rows = [row for row in rows if row.get("errors", 0) > 0]
    hidden_count = len(rows) - len(visible_rows)
    return visible_rows, hidden_count


def get_stack_config(stack_by: str) -> tuple[list[str], dict[str, str], dict[str, str], str, str]:
    if stack_by == "error_family":
        return (
            ERROR_FAMILY_ORDER,
            {name: name for name in ERROR_FAMILY_ORDER},
            ERROR_FAMILY_COLORS,
            "样本错误率排序图（按错误类型叠加）",
            "柱体内部颜色表示不同错误类型对总错误率的贡献",
        )
    if stack_by == "mechanism":
        return (
            MECHANISM_ORDER,
            MECHANISM_LABELS,
            MECHANISM_COLORS,
            "样本错误率排序图（按高层机制叠加）",
            "柱体内部颜色表示不同高层机制对总错误率的贡献",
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


def _collect_section_boundaries(rows: list[dict[str, Any]], field_name: str) -> list[tuple[int, str, int]]:
    last_value = None
    boundaries: list[tuple[int, str, int]] = []
    start_idx = 0

    for idx, row in enumerate(rows):
        value = str(row.get(field_name) or "")
        if last_value is None:
            last_value = value
            start_idx = idx
            continue
        if value != last_value:
            boundaries.append((start_idx, last_value, idx - 1))
            start_idx = idx
            last_value = value

    if rows:
        boundaries.append((start_idx, str(rows[-1].get(field_name) or ""), len(rows) - 1))

    return boundaries


def _draw_section_separators(
    ax: Any,
    rows: list[dict[str, Any]],
    field_name: str,
    label_map: dict[str, str],
    line_color: str,
    line_style: str,
    line_width: float,
    show_section_counts: bool = False,
) -> None:
    boundaries = _collect_section_boundaries(rows, field_name)

    for idx in range(1, len(boundaries)):
        start, _section_value, _end = boundaries[idx]
        ax.axvline(start - 0.5, color=line_color, linestyle=line_style, linewidth=line_width, alpha=0.9)

    for start, section_value, end in boundaries:
        center = (start + end) / 2
        section_label = label_map.get(section_value, section_value)
        ax.text(
            center,
            101.5,
            section_label,
            ha="center",
            va="bottom",
            fontsize=9,
            color="#444444",
            clip_on=False,
        )
        if show_section_counts:
            ax.annotate(
                f"n={end - start + 1}",
                xy=(center, 101.5),
                xytext=(22, 0),
                textcoords="offset points",
                ha="left",
                va="bottom",
                fontsize=8,
                color="#666666",
                annotation_clip=False,
            )


def _add_absolute_error_axis(ax: Any, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return

    attempt_counts = Counter(int(row.get("attempts", 0)) for row in rows if int(row.get("attempts", 0)) > 0)
    if not attempt_counts:
        return

    attempt_scale = attempt_counts.most_common(1)[0][0]

    secax = ax.secondary_yaxis(
        "right",
        functions=(
            lambda pct: pct * attempt_scale / 100.0,
            lambda count: count * 100.0 / attempt_scale,
        ),
    )
    if len(attempt_counts) == 1:
        secax.set_ylabel("绝对错误数量")
    else:
        secax.set_ylabel(f"绝对错误数量（按常见 attempts={attempt_scale} 换算）")

    max_count = int(np.ceil(ax.get_ylim()[1] * attempt_scale / 100.0))
    tick_step = max(1, int(np.ceil(max_count / 6)))
    secax.set_yticks(np.arange(0, max_count + 0.001, tick_step))


def _set_count_xticks(ax: Any, row_count: int) -> None:
    if row_count <= 0:
        return

    positions: list[int] = []
    labels: list[str] = []
    for count in range(10, row_count + 1, 10):
        positions.append(count - 1)
        labels.append(str(count))
    if row_count < 10:
        positions = [row_count - 1]
        labels = [str(row_count)]
    elif (row_count - 1) not in positions:
        positions.append(row_count - 1)
        labels.append(str(row_count))

    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=0, fontsize=8)


def plot_ranked_error_rates(
    rows: list[dict[str, Any]],
    output_path: Path,
    stack_by: str,
    hidden_zero_error_count: int = 0,
    section_by: str = "difficulty",
) -> None:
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
    ax.set_xlabel("错误样本累计计数")
    ax.set_ylabel("错误率 (%)")
    ax.set_ylim(0, 106)
    ax.set_xlim(-0.8, len(rows) - 0.2)
    _set_count_xticks(ax, len(rows))
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    _add_absolute_error_axis(ax, rows)
    if section_by == "difficulty":
        _draw_section_separators(
            ax,
            rows,
            field_name="difficulty",
            label_map=DIFFICULTY_LABELS,
            line_color="#333333",
            line_style="-",
            line_width=1.6,
            show_section_counts=True,
        )
    elif section_by == "model":
        _draw_section_separators(
            ax,
            rows,
            field_name="model",
            label_map=MODEL_LABELS,
            line_color="#111111",
            line_style="-",
            line_width=2.2,
        )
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
    fig.text(
        0.5,
        0.955,
        f"仅显示出现过错误的样本；隐藏零错误样本 {hidden_zero_error_count} 个",
        ha="center",
        va="top",
        fontsize=9,
        color="#666666",
    )

    fig.tight_layout(rect=(0.02, 0.08, 0.995, 0.92))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_ranked_error_rates_by_strategy_model_sections(
    rows: list[dict[str, Any]],
    output_path: Path,
    hidden_zero_error_count: int = 0,
) -> None:
    if not rows:
        raise ValueError("No sample rows available for plotting.")

    x = np.arange(len(rows))
    fig_width = max(18, len(rows) * 0.16)
    fig, ax = plt.subplots(figsize=(fig_width, 7.8))

    model_order = _get_present_model_order(rows)
    strategy_order = [name for name in STRATEGY_ORDER if any(f"{model}::{name}" in row.get("stack_error_rates", {}) for model in model_order for row in rows)]
    if not strategy_order:
        strategy_order = STRATEGY_ORDER[:]

    bottoms = np.zeros(len(rows))
    for model in model_order:
        model_bottoms = bottoms.copy()
        for strategy in strategy_order:
            key = f"{model}::{strategy}"
            heights = [row.get("stack_error_rates", {}).get(key, 0.0) * 100.0 for row in rows]
            if not any(height > 0 for height in heights):
                continue
            ax.bar(
                x,
                heights,
                width=0.85,
                bottom=bottoms,
                color=STRATEGY_COLORS.get(strategy, "#999999"),
                edgecolor="none",
                linewidth=0.0,
            )
            bottoms += np.array(heights)

        model_heights = bottoms - model_bottoms
        if any(height > 0 for height in model_heights):
            ax.bar(
                x,
                model_heights,
                width=0.85,
                bottom=model_bottoms,
                fill=False,
                edgecolor="#111111",
                linewidth=1.1,
            )

    ax.axhline(70, color="#d62728", linestyle="--", linewidth=1.2)
    ax.axhline(50, color="#ff7f0e", linestyle=":", linewidth=1.0)

    ax.set_title("样本错误率排序图（按模型分层、按策略着色）")
    ax.set_xlabel("错误样本累计计数")
    ax.set_ylabel("错误率 (%)")
    ax.set_ylim(0, 106)
    ax.set_xlim(-0.8, len(rows) - 0.2)
    _set_count_xticks(ax, len(rows))
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    _add_absolute_error_axis(ax, rows)
    _draw_section_separators(
        ax,
        rows,
        field_name="difficulty",
        label_map=DIFFICULTY_LABELS,
        line_color="#333333",
        line_style="-",
        line_width=1.6,
        show_section_counts=True,
    )

    legend_handles = [
        Patch(facecolor=STRATEGY_COLORS.get(strategy, "#999999"), edgecolor="none", label=STRATEGY_LABELS.get(strategy, strategy))
        for strategy in strategy_order
    ]
    ax.legend(handles=legend_handles, frameon=False, loc="upper right")

    model_text = "自下而上模型顺序：" + " -> ".join(MODEL_LABELS.get(model, model) for model in model_order)
    fig.text(
        0.5,
        0.98,
        f"按难度优先排序（Extra→Hard→Medium→Easy），再按样本错误率降序；{model_text}",
        ha="center",
        va="top",
        fontsize=10,
        color="#444444",
    )
    fig.text(
        0.5,
        0.955,
        f"仅显示出现过错误的样本；隐藏零错误样本 {hidden_zero_error_count} 个；黑色边框用于分隔不同模型层",
        ha="center",
        va="top",
        fontsize=9,
        color="#666666",
    )

    fig.tight_layout(rect=(0.02, 0.08, 0.995, 0.92))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)