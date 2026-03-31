"""Analyze reflection backfill outputs with an LLM-assisted multi-stage pipeline."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml

project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.common.llm_client import UnifiedLLMClient
from src.data_loader.factory import DataLoaderFactory
from src.data_loader.models import Sample
from src.scripts.historical_log_error_support import HistoricalLogErrorResolver, iter_latest_log_records
from src.scripts.run_batch_test import PROVIDER_CONCURRENCY, get_provider


DEFAULT_ANALYSIS_MODEL = "deepseek-chat"
DEFAULT_LABEL_CHUNK_SIZE = 120
MECHANISM_TOP_LEVEL_ORDER = [
    "reasoning_failure",
    "insufficient_information",
    "sql_construction_or_execution",
    "evaluation_or_annotation_issue",
    "other_or_unclear",
]
MECHANISM_TOP_LEVEL_ALIASES = {
    "reasoning failure": "reasoning_failure",
    "reasoning_failure": "reasoning_failure",
    "reasoning": "reasoning_failure",
    "推理失败": "reasoning_failure",
    "信息不足": "insufficient_information",
    "insufficient information": "insufficient_information",
    "missing information": "insufficient_information",
    "information gap": "insufficient_information",
    "sql construction or execution": "sql_construction_or_execution",
    "sql_construction_or_execution": "sql_construction_or_execution",
    "execution issue": "sql_construction_or_execution",
    "syntax or execution": "sql_construction_or_execution",
    "sql构造或执行问题": "sql_construction_or_execution",
    "sql构造/执行问题": "sql_construction_or_execution",
    "评估或标注口径问题": "evaluation_or_annotation_issue",
    "evaluation or annotation issue": "evaluation_or_annotation_issue",
    "evaluation_or_annotation_issue": "evaluation_or_annotation_issue",
    "annotation issue": "evaluation_or_annotation_issue",
    "评估问题": "evaluation_or_annotation_issue",
    "其他": "other_or_unclear",
    "other": "other_or_unclear",
    "unclear": "other_or_unclear",
    "other_or_unclear": "other_or_unclear",
}


@dataclass
class ParsedRecord:
    raw: dict[str, Any]
    sample: Sample | None
    difficulty: str | None


def analysis_identity(row: dict[str, Any]) -> str:
    return "::".join(
        [
            str(row.get("dataset") or ""),
            str(row.get("strategy") or ""),
            str(row.get("model") or ""),
            str(row.get("sample_id") or ""),
        ]
    )


def get_concurrency_limit(model_name: str, _batch_mode: bool = False) -> int:
    provider = get_provider(model_name)
    return max(1, int(PROVIDER_CONCURRENCY.get(provider, 3)))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LLM-assisted reflection analysis")
    parser.add_argument("--input", default=None, help="Reflection backfill JSONL input")
    parser.add_argument(
        "--reports",
        nargs="+",
        default=None,
        help="Optional report JSON files; when provided, load wrong latest log records directly from report logs instead of a backfill JSONL",
    )
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--path-config", default="path.yaml")
    parser.add_argument("--analysis-model", default=DEFAULT_ANALYSIS_MODEL)
    parser.add_argument("--max-workers", type=int, default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-records", type=int, default=None)
    parser.add_argument("--label-chunk-size", type=int, default=DEFAULT_LABEL_CHUNK_SIZE)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-llm-summary", action="store_true")
    return parser.parse_args()


def load_yaml(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def ensure_output_dir(path: str | None) -> Path:
    if path:
        out_dir = Path(path)
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(project_root) / "log" / "reports" / f"reflection_analysis_{timestamp}"
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


def read_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def _record_has_error(row: dict[str, Any]) -> bool:
    output = row.get("output") or {}
    status = output.get("status", row.get("status"))
    predicted_sql = output.get("predicted_sql") or output.get("final_answer_sql") or row.get("predicted_sql")
    evaluation = output.get("evaluation") or row.get("evaluation") or {}
    execution_match = evaluation.get("execution_match")

    if status != "success":
        return True
    if predicted_sql is None:
        return True
    if isinstance(predicted_sql, str) and not predicted_sql.strip():
        return True
    if execution_match is False:
        return True
    return False


def load_rows_from_reports(
    report_paths: list[str],
    limit: int | None = None,
    error_resolver: HistoricalLogErrorResolver | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    seen_identities: set[str] = set()

    for report_path_str in report_paths:
        report_path = Path(report_path_str)
        if not report_path.is_absolute():
            report_path = Path(project_root) / report_path
        if not report_path.exists():
            continue

        report_entries = json.loads(report_path.read_text(encoding="utf-8"))
        for entry in report_entries:
            log_path_str = str(entry.get("log_path") or "").strip()
            if not log_path_str:
                continue
            log_path = Path(log_path_str)
            if not log_path.is_absolute():
                log_path = Path(project_root) / log_path
            if not log_path.exists():
                continue

            for record in iter_latest_log_records(log_path):
                dataset = entry.get("dataset") or record.get("dataset")
                has_error = (
                    error_resolver.record_has_error(record, str(dataset or ""))
                    if error_resolver is not None
                    else _record_has_error(record)
                )
                if not has_error:
                    continue

                output = record.get("output") or {}
                evaluation = (
                    error_resolver.get_or_compute_evaluation(record, str(dataset or ""))
                    if error_resolver is not None
                    else output.get("evaluation") or record.get("evaluation") or {}
                )
                row = {
                    "dataset": dataset,
                    "strategy": entry.get("strategy") or record.get("strategy"),
                    "model": entry.get("model") or record.get("model"),
                    "sample_id": record.get("sample_id"),
                    "db_id": record.get("db_id"),
                    "question": record.get("question"),
                    "gold_sql": record.get("gold_sql"),
                    "predicted_sql": output.get("predicted_sql") or output.get("final_answer_sql") or record.get("predicted_sql"),
                    "status": output.get("status", record.get("status")),
                    "error_message": output.get("error_message") or record.get("error_message"),
                    "evaluation": evaluation,
                    "reflection": output.get("reflection") or record.get("reflection"),
                    "source_report": str(report_path),
                    "source_log_path": str(log_path),
                }
                identity = analysis_identity(row)
                if identity == "::::" or identity in seen_identities:
                    continue
                seen_identities.add(identity)
                rows.append(row)
                if limit is not None and len(rows) >= limit:
                    return rows

    return rows


def build_full_dataset_config(config: dict[str, Any]) -> dict[str, Any]:
    effective_config = dict(config)
    sampling_override = dict(effective_config.get("sampling", {}))
    sampling_override["enabled"] = False
    sampling_override["n_per_difficulty"] = None
    sampling_override["difficulties"] = None
    effective_config["sampling"] = sampling_override
    return effective_config


def load_samples_by_dataset(
    datasets: set[str],
    path_config: dict[str, Any],
    config: dict[str, Any],
) -> dict[str, dict[str, Sample]]:
    sample_maps: dict[str, dict[str, Sample]] = {}
    effective_config = build_full_dataset_config(config)
    for dataset in datasets:
        bundle = DataLoaderFactory.load_dataset(
            dataset,
            path_config,
            effective_config,
            apply_sampling=False,
        )
        sample_maps[dataset] = {sample.sample_id: sample for sample in bundle.samples}
    return sample_maps


def enrich_records(
    rows: list[dict[str, Any]],
    path_config: dict[str, Any],
    config: dict[str, Any],
) -> list[ParsedRecord]:
    datasets = {row["dataset"] for row in rows if row.get("dataset")}
    sample_maps = load_samples_by_dataset(datasets, path_config, config)
    parsed: list[ParsedRecord] = []
    for row in rows:
        sample = sample_maps.get(row.get("dataset"), {}).get(row.get("sample_id"))
        difficulty = sample.difficulty if sample is not None else None
        parsed.append(ParsedRecord(raw=row, sample=sample, difficulty=difficulty))
    return parsed


def summarize_steps(steps: list[dict[str, Any]] | None) -> list[str]:
    if not steps:
        return []
    summaries: list[str] = []
    for step in steps[:6]:
        step_type = step.get("type", "unknown")
        if step_type == "execute_sql":
            query = str(step.get("query", "")).strip().replace("\n", " ")
            summaries.append(f"execute_sql: {query[:180]}")
        elif step_type == "get_schema":
            tables = step.get("tables", [])
            summaries.append(f"get_schema: {tables}")
        elif step_type == "profile_column":
            summaries.append(
                f"profile_column: {step.get('table_name')}.{step.get('column_name')}"
            )
        elif step_type == "final_reflection":
            summaries.append(f"final_reflection: {step.get('explanation', '')[:180]}")
        else:
            summaries.append(f"{step_type}: {json.dumps(step, ensure_ascii=False)[:180]}")
    return summaries


def truncate_text(text: str | None, max_chars: int) -> str:
    value = (text or "").strip()
    if len(value) <= max_chars:
        return value
    return value[: max_chars - 15].rstrip() + "\n...[truncated]"


def build_stage_a_prompts(record: ParsedRecord) -> tuple[str, str]:
    raw = record.raw
    reflection = raw.get("reflection") or {}
    evaluation = raw.get("evaluation") or {}
    reflection_steps = summarize_steps(reflection.get("steps"))
    system_prompt = """You are a senior NL2SQL error analyst.

Your job is to read one failed Text-to-SQL sample and produce a compact, evidence-grounded JSON analysis.

Rules:
1. Do not invent fixed taxonomy labels from outside the case. Use short open-ended failure phrases.
2. Identify all independently result-changing concrete failure modes that materially contribute to the wrong result. Usually there are 1 to 3 modes.
3. Failure-mode labels must be concrete SQL/debugging issues at the level of a repair action, such as wrong join path, missing extremum filter, extra output columns, wrong aggregation target, incorrect literal normalization, missing grouping, unnecessary cast, or incorrect set operation.
4. Do not use the top-level mechanism labels as failure-mode labels. Never use reasoning_failure, insufficient_information, sql_construction_or_execution, evaluation_or_annotation_issue, or other_or_unclear inside weighted_failure_modes unless the case is truly too ambiguous and needs_human_review=true.
5. Assign failure-mode weights that sum to 1.0 based on causal importance.
6. Use these top-level mechanism labels exactly when classifying root cause source:
     - reasoning_failure: the model had enough evidence but reasoned incorrectly.
     - insufficient_information: the model/agent failed to retrieve or inspect enough schema, value, or execution evidence.
     - sql_construction_or_execution: the main problem is malformed SQL, unsupported SQL, execution-only issue, or output formatting/construction failure.
     - evaluation_or_annotation_issue: the prediction seems correct/equivalent but was marked wrong due to evaluation, gold SQL, or annotation mismatch.
     - other_or_unclear: evidence is mixed or insufficient.
7. Mechanism top-level weights must sum to 1.0. Mechanism subcategory weights must also sum to 1.0.
8. Evidence must quote or closely paraphrase specific text from reflection, SQL mismatch, or evaluation_error.
9. Return strict JSON only. No markdown, no commentary.

Return this schema exactly:
{
  "summary": "...",
    "weighted_failure_modes": [
        {"label": "...", "weight": 0.0}
    ],
  "primary_failure_modes": ["..."],
  "secondary_failure_modes": ["..."],
    "mechanism_top_levels": [
        {"label": "reasoning_failure|insufficient_information|sql_construction_or_execution|evaluation_or_annotation_issue|other_or_unclear", "weight": 0.0}
    ],
    "mechanism_subcategories": [
        {"parent_label": "reasoning_failure|insufficient_information|sql_construction_or_execution|evaluation_or_annotation_issue|other_or_unclear", "label": "...", "weight": 0.0}
    ],
  "evidence_spans": [
    {"source": "reflection|sql_diff|evaluation_error", "text": "..."}
  ],
  "minimal_fix_direction": "...",
  "confidence": 0.0,
  "needs_human_review": false,
  "notes": "..."
}"""

    user_prompt = f"""Sample metadata:
- dataset: {raw.get('dataset')}
- strategy: {raw.get('strategy')}
- model: {raw.get('model')}
- sample_id: {raw.get('sample_id')}
- db_id: {raw.get('db_id')}
- difficulty: {record.difficulty or 'unknown'}

Question:
{raw.get('question')}

Gold SQL:
{raw.get('gold_sql')}

Predicted SQL:
{raw.get('predicted_sql')}

Evaluation error:
{evaluation.get('error') or '(none)'}

Reflection explanation:
{truncate_text((reflection.get('explanation') or ''), 1200) or '(missing)'}

Reflection steps summary:
{json.dumps(reflection_steps, ensure_ascii=False, indent=2)}

Produce the sample-level JSON analysis now."""
    return system_prompt, user_prompt


def extract_json_candidates(text: str) -> list[str]:
    text = text.strip()
    candidates: list[str] = []
    if text:
        candidates.append(text)
    for block in re.findall(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL):
        candidates.append(block)

    depth = 0
    in_string = False
    escape_next = False
    start: int | None = None
    for index, ch in enumerate(text):
        if escape_next:
            escape_next = False
            continue
        if ch == "\\":
            escape_next = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "{" and depth == 0:
            start = index
            depth = 1
            continue
        if ch == "{" and depth > 0:
            depth += 1
            continue
        if ch == "}" and depth > 0:
            depth -= 1
            if depth == 0 and start is not None:
                candidates.append(text[start : index + 1])
                start = None
    return candidates


def parse_json_response(text: str) -> dict[str, Any]:
    for candidate in extract_json_candidates(text):
        try:
            payload = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, dict):
            return payload
    raise ValueError(f"Failed to parse JSON response: {text[:400]}")


def slugify_label(text: str) -> str:
    value = re.sub(r"[^\w]+", "_", str(text).strip().lower(), flags=re.UNICODE).strip("_")
    return value or "uncategorized"


def normalize_label_key(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def ensure_list_of_strings(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    result: list[str] = []
    seen: set[str] = set()
    for value in values:
        text = str(value).strip()
        normalized = normalize_label_key(text)
        if text and normalized not in seen:
            result.append(text)
            seen.add(normalized)
    return result


def normalize_mechanism_top_level_label(value: Any) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    normalized = normalize_label_key(text).replace("-", "_")
    normalized = re.sub(r"\s+", "_", normalized)
    return MECHANISM_TOP_LEVEL_ALIASES.get(normalized) or MECHANISM_TOP_LEVEL_ALIASES.get(text) or ""


def normalize_weighted_items(
    values: Any,
    *,
    allowed_labels: set[str] | None = None,
    top_level: bool = False,
    require_parent_label: bool = False,
) -> list[dict[str, Any]]:
    if not isinstance(values, list):
        return []

    raw_items: list[dict[str, Any]] = []
    for value in values:
        if isinstance(value, dict):
            label = str(value.get("label") or "").strip()
            parent_label = str(value.get("parent_label") or "").strip()
            weight = value.get("weight", 0.0)
        else:
            label = str(value or "").strip()
            parent_label = ""
            weight = 1.0

        if top_level:
            label = normalize_mechanism_top_level_label(label)
        if not label:
            continue

        if require_parent_label:
            parent_label = normalize_mechanism_top_level_label(parent_label)
            if not parent_label:
                continue

        if allowed_labels is not None and label not in allowed_labels:
            continue

        try:
            numeric_weight = float(weight)
        except (TypeError, ValueError):
            numeric_weight = 0.0
        if numeric_weight < 0:
            numeric_weight = 0.0

        raw_items.append(
            {
                "label": label,
                "parent_label": parent_label,
                "weight": numeric_weight,
            }
        )

    if not raw_items:
        return []

    total = sum(item["weight"] for item in raw_items)
    if total <= 0:
        fallback_weight = 1.0 / len(raw_items)
        for item in raw_items:
            item["weight"] = fallback_weight
    else:
        for item in raw_items:
            item["weight"] = item["weight"] / total

    aggregated: dict[tuple[str, str], dict[str, Any]] = {}
    for item in raw_items:
        key = (item["parent_label"], normalize_label_key(item["label"]))
        if key not in aggregated:
            aggregated[key] = {
                "label": item["label"],
                "parent_label": item["parent_label"],
                "weight": 0.0,
            }
        aggregated[key]["weight"] += item["weight"]

    normalized = sorted(
        aggregated.values(),
        key=lambda item: (-item["weight"], item["parent_label"], item["label"]),
    )
    total = sum(item["weight"] for item in normalized)
    if total > 0:
        for item in normalized:
            item["weight"] = item["weight"] / total
    return normalized


def normalize_stage_a_payload(payload: dict[str, Any]) -> dict[str, Any]:
    evidence_spans = payload.get("evidence_spans")
    if not isinstance(evidence_spans, list):
        evidence_spans = []
    normalized_evidence: list[dict[str, str]] = []
    for item in evidence_spans[:6]:
        if not isinstance(item, dict):
            continue
        source = str(item.get("source", "unknown")).strip() or "unknown"
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        normalized_evidence.append({"source": source, "text": text})

    confidence = payload.get("confidence", 0.0)
    try:
        confidence_value = float(confidence)
    except (TypeError, ValueError):
        confidence_value = 0.0

    weighted_failure_modes = normalize_weighted_items(payload.get("weighted_failure_modes"))
    mechanism_top_levels = normalize_weighted_items(
        payload.get("mechanism_top_levels"),
        allowed_labels=set(MECHANISM_TOP_LEVEL_ORDER),
        top_level=True,
    )
    mechanism_subcategories = normalize_weighted_items(
        payload.get("mechanism_subcategories"),
        require_parent_label=True,
    )

    primary_failure_modes = ensure_list_of_strings(payload.get("primary_failure_modes"))
    secondary_failure_modes = ensure_list_of_strings(payload.get("secondary_failure_modes"))
    if not primary_failure_modes and weighted_failure_modes:
        primary_failure_modes = [weighted_failure_modes[0]["label"]]
    if not secondary_failure_modes and len(weighted_failure_modes) > 1:
        secondary_failure_modes = [item["label"] for item in weighted_failure_modes[1:]]

    return {
        "summary": str(payload.get("summary", "")).strip(),
        "weighted_failure_modes": weighted_failure_modes,
        "primary_failure_modes": primary_failure_modes,
        "secondary_failure_modes": secondary_failure_modes,
        "mechanism_top_levels": mechanism_top_levels,
        "mechanism_subcategories": mechanism_subcategories,
        "evidence_spans": normalized_evidence,
        "minimal_fix_direction": str(payload.get("minimal_fix_direction", "")).strip(),
        "confidence": max(0.0, min(confidence_value, 1.0)),
        "needs_human_review": bool(payload.get("needs_human_review", False)),
        "notes": str(payload.get("notes", "")).strip(),
    }


def load_existing_sample_analysis(path: Path) -> dict[str, dict[str, Any]]:
    if not path.exists():
        return {}
    existing: dict[str, dict[str, Any]] = {}
    for row in read_jsonl(path):
        identity = analysis_identity(row)
        if identity != "::::" and row.get("analysis_status") not in {"llm_error", "missing_reflection_explanation"}:
            existing[identity] = row
    return existing


def infer_reflection_status(raw: dict[str, Any], explanation: str, reflection: dict[str, Any]) -> str:
    status = str(raw.get("status") or "").strip().lower()
    if status == "ok":
        return "ok"
    if status == "error":
        return "error"
    if explanation:
        return "ok"
    if reflection:
        return "missing_explanation"
    return "missing"


def analyze_samples(
    records: list[ParsedRecord],
    llm_client: UnifiedLLMClient,
    output_path: Path,
    resume: bool,
    max_workers: int,
) -> list[dict[str, Any]]:
    existing = load_existing_sample_analysis(output_path) if resume else {}
    analyzed: list[dict[str, Any]] = list(existing.values())

    pending_records = [
        record
        for record in records
        if analysis_identity(record.raw) not in existing
    ]

    if not pending_records:
        return analyzed

    def analyze_record(record: ParsedRecord) -> dict[str, Any]:
        raw = record.raw
        sample_id = raw.get("sample_id")

        reflection = raw.get("reflection") or {}
        explanation = (reflection.get("explanation") or "").strip()
        base_row = {
            "dataset": raw.get("dataset"),
            "strategy": raw.get("strategy"),
            "model": raw.get("model"),
            "sample_id": sample_id,
            "db_id": raw.get("db_id"),
            "difficulty": record.difficulty,
            "question": raw.get("question"),
            "gold_sql": raw.get("gold_sql"),
            "predicted_sql": raw.get("predicted_sql"),
            "evaluation": raw.get("evaluation"),
            "reflection_status": infer_reflection_status(raw, explanation, reflection),
            "reflection_explanation_missing": not bool(explanation),
            "reflection_error_message": raw.get("error_message"),
            "reflection_explanation": explanation,
        }

        try:
            system_prompt, user_prompt = build_stage_a_prompts(record)
            response = llm_client.generate(system_prompt, user_prompt, temperature=0.0)
            payload = normalize_stage_a_payload(parse_json_response(response.text))
            return {
                **base_row,
                "analysis_status": "ok",
                **payload,
            }
        except Exception as exc:
            return {
                **base_row,
                "analysis_status": "llm_error",
                "summary": "",
                "weighted_failure_modes": [],
                "primary_failure_modes": [],
                "secondary_failure_modes": [],
                "mechanism_top_levels": [],
                "mechanism_subcategories": [],
                "evidence_spans": [],
                "minimal_fix_direction": "",
                "confidence": 0.0,
                "needs_human_review": True,
                "notes": str(exc),
            }

    mode = "a" if output_path.exists() and resume else "w"
    write_lock = threading.Lock()
    with output_path.open(mode, encoding="utf-8") as out:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [executor.submit(analyze_record, record) for record in pending_records]
            for future in as_completed(futures):
                result_row = future.result()
                with write_lock:
                    out.write(json.dumps(result_row, ensure_ascii=False) + "\n")
                    out.flush()
                analyzed.append(result_row)

    return analyzed


def build_stage_b_prompts(labels: list[str]) -> tuple[str, str]:
    system_prompt = """You are normalizing open-ended NL2SQL failure labels into canonical modes.

Rules:
1. Merge only genuinely similar labels.
2. Do not over-merge labels with different repair actions.
3. For concrete failure modes, prefer repair-action-level labels such as wrong join path, missing extremum filter, extra output columns, wrong aggregation target, or wrong literal normalization.
4. Avoid collapsing concrete labels into broad umbrella labels such as reasoning_error, construction_error, evaluation_issue, or mismatch unless every merged variant truly shares one identical repair action.
5. Each canonical mode must have a short label and a clear definition.
6. Return strict JSON only.

Return this schema exactly:
{
  "canonical_modes": [
    {
      "canonical_label": "...",
      "definition": "...",
      "variant_labels": ["...", "..."]
    }
  ]
}"""
    user_prompt = f"Normalize these open-ended failure labels into canonical modes:\n{json.dumps(labels, ensure_ascii=False, indent=2)}"
    return system_prompt, user_prompt


def chunk_list(items: list[str], chunk_size: int) -> list[list[str]]:
    return [items[index : index + chunk_size] for index in range(0, len(items), chunk_size)]


def normalize_canonical_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    items = payload.get("canonical_modes")
    if not isinstance(items, list):
        return []
    normalized: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        canonical_label = str(item.get("canonical_label", "")).strip()
        definition = str(item.get("definition", "")).strip()
        variants = ensure_list_of_strings(item.get("variant_labels"))
        if not canonical_label or not variants:
            continue
        normalized.append(
            {
                "canonical_mode_id": slugify_label(canonical_label),
                "canonical_label": canonical_label,
                "definition": definition,
                "merged_variants": variants,
            }
        )
    return normalized


def build_canonical_modes(
    sample_rows: list[dict[str, Any]],
    llm_client: UnifiedLLMClient,
    output_path: Path,
    chunk_size: int,
    resume: bool,
) -> list[dict[str, Any]]:
    return build_canonical_modes_from_labels(
        labels=sorted(
            {
                label
                for row in sample_rows
                if row.get("analysis_status") == "ok"
                for label in row.get("primary_failure_modes", [])
                + row.get("secondary_failure_modes", [])
                + [item.get("label") for item in row.get("weighted_failure_modes", []) if item.get("label")]
            }
        ),
        llm_client=llm_client,
        output_path=output_path,
        chunk_size=chunk_size,
        resume=resume,
        context_label="failure modes",
    )


def build_canonical_modes_from_labels(
    labels: list[str],
    llm_client: UnifiedLLMClient,
    output_path: Path,
    chunk_size: int,
    resume: bool,
    context_label: str,
) -> list[dict[str, Any]]:
    if output_path.exists() and resume:
        return json.loads(output_path.read_text(encoding="utf-8"))

    if not labels:
        output_path.write_text("[]", encoding="utf-8")
        return []

    first_pass_modes: list[dict[str, Any]] = []
    for label_chunk in chunk_list(labels, chunk_size):
        system_prompt, user_prompt = build_stage_b_prompts(label_chunk)
        user_prompt = f"Context: {context_label}\n\n{user_prompt}"
        response = llm_client.generate(system_prompt, user_prompt, temperature=0.0)
        payload = parse_json_response(response.text)
        first_pass_modes.extend(normalize_canonical_payload(payload))

    if len(first_pass_modes) <= chunk_size:
        merged_modes = merge_mode_definitions(first_pass_modes)
    else:
        second_pass_input = sorted({mode["canonical_label"] for mode in first_pass_modes})
        system_prompt, user_prompt = build_stage_b_prompts(second_pass_input)
        user_prompt = f"Context: {context_label}\n\n{user_prompt}"
        response = llm_client.generate(system_prompt, user_prompt, temperature=0.0)
        payload = parse_json_response(response.text)
        second_pass_modes = normalize_canonical_payload(payload)
        merged_modes = merge_second_pass_modes(first_pass_modes, second_pass_modes)

    output_path.write_text(json.dumps(merged_modes, ensure_ascii=False, indent=2), encoding="utf-8")
    return merged_modes


def build_grouped_canonical_modes(
    grouped_labels: dict[str, list[str]],
    llm_client: UnifiedLLMClient,
    output_path: Path,
    chunk_size: int,
    resume: bool,
    context_label: str,
) -> list[dict[str, Any]]:
    if output_path.exists() and resume:
        return json.loads(output_path.read_text(encoding="utf-8"))

    all_modes: list[dict[str, Any]] = []
    for parent_label, labels in sorted(grouped_labels.items()):
        parent_output_path = output_path.parent / f".{slugify_label(parent_label)}_{output_path.name}"
        modes = build_canonical_modes_from_labels(
            labels=sorted(set(labels)),
            llm_client=llm_client,
            output_path=parent_output_path,
            chunk_size=chunk_size,
            resume=resume,
            context_label=f"{context_label} under {parent_label}",
        )
        for mode in modes:
            all_modes.append({**mode, "parent_label": parent_label})

    output_path.write_text(json.dumps(all_modes, ensure_ascii=False, indent=2), encoding="utf-8")
    return all_modes


def collect_mechanism_subcategory_labels(rows: list[dict[str, Any]]) -> dict[str, list[str]]:
    grouped_labels: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        if row.get("analysis_status") != "ok":
            continue
        for item in row.get("mechanism_subcategories", []):
            if not isinstance(item, dict):
                continue
            parent_label = normalize_mechanism_top_level_label(item.get("parent_label"))
            label = str(item.get("label") or "").strip()
            if parent_label and label:
                grouped_labels[parent_label].add(label)
    return {key: sorted(values) for key, values in grouped_labels.items()}


def merge_mode_definitions(modes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for mode in modes:
        mode_id = mode["canonical_mode_id"]
        if mode_id not in merged:
            merged[mode_id] = {
                **mode,
                "merged_variants": list(mode["merged_variants"]),
            }
            continue
        existing = merged[mode_id]
        existing["merged_variants"] = sorted(
            set(existing["merged_variants"]) | set(mode["merged_variants"])
        )
        if not existing.get("definition") and mode.get("definition"):
            existing["definition"] = mode["definition"]
    return sorted(merged.values(), key=lambda item: item["canonical_label"])


def merge_second_pass_modes(
    first_pass_modes: list[dict[str, Any]],
    second_pass_modes: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    first_label_to_variants = {
        mode["canonical_label"]: set(mode["merged_variants"])
        for mode in merge_mode_definitions(first_pass_modes)
    }
    expanded: list[dict[str, Any]] = []
    for mode in second_pass_modes:
        variant_pool: set[str] = set()
        for label in mode["merged_variants"]:
            variant_pool |= first_label_to_variants.get(label, {label})
        expanded.append(
            {
                "canonical_mode_id": mode["canonical_mode_id"],
                "canonical_label": mode["canonical_label"],
                "definition": mode.get("definition", ""),
                "merged_variants": sorted(variant_pool),
            }
        )
    return merge_mode_definitions(expanded)


def apply_canonical_modes(
    sample_rows: list[dict[str, Any]],
    canonical_modes: list[dict[str, Any]],
    canonical_mechanism_subcategory_modes: list[dict[str, Any]],
    output_path: Path,
) -> list[dict[str, Any]]:
    variant_map: dict[str, str] = {}
    for mode in canonical_modes:
        variant_map[normalize_label_key(mode["canonical_label"])] = mode["canonical_label"]
        for variant in mode.get("merged_variants", []):
            variant_map[normalize_label_key(variant)] = mode["canonical_label"]

    mechanism_variant_map: dict[tuple[str, str], str] = {}
    for mode in canonical_mechanism_subcategory_modes:
        parent_label = str(mode.get("parent_label") or "").strip()
        if not parent_label:
            continue
        mechanism_variant_map[(parent_label, normalize_label_key(mode["canonical_label"]))] = mode["canonical_label"]
        for variant in mode.get("merged_variants", []):
            mechanism_variant_map[(parent_label, normalize_label_key(variant))] = mode["canonical_label"]

    remapped: list[dict[str, Any]] = []
    with output_path.open("w", encoding="utf-8") as out:
        for row in sample_rows:
            canonical_primary = [
                variant_map.get(normalize_label_key(label), label)
                for label in row.get("primary_failure_modes", [])
            ]
            canonical_secondary = [
                variant_map.get(normalize_label_key(label), label)
                for label in row.get("secondary_failure_modes", [])
            ]

            weighted_counter: dict[str, float] = defaultdict(float)
            for item in row.get("weighted_failure_modes", []):
                label = str(item.get("label") or "").strip()
                if not label:
                    continue
                canonical_label = variant_map.get(normalize_label_key(label), label)
                try:
                    weight = float(item.get("weight", 0.0))
                except (TypeError, ValueError):
                    weight = 0.0
                if weight > 0:
                    weighted_counter[canonical_label] += weight

            canonical_weighted_failure_modes = [
                {"label": label, "weight": weight}
                for label, weight in sorted(weighted_counter.items(), key=lambda pair: (-pair[1], pair[0]))
            ]
            total_weight = sum(item["weight"] for item in canonical_weighted_failure_modes)
            if total_weight > 0:
                for item in canonical_weighted_failure_modes:
                    item["weight"] = item["weight"] / total_weight

            mechanism_counter: dict[tuple[str, str], float] = defaultdict(float)
            for item in row.get("mechanism_subcategories", []):
                parent_label = normalize_mechanism_top_level_label(item.get("parent_label"))
                label = str(item.get("label") or "").strip()
                if not parent_label or not label:
                    continue
                canonical_label = mechanism_variant_map.get(
                    (parent_label, normalize_label_key(label)),
                    label,
                )
                try:
                    weight = float(item.get("weight", 0.0))
                except (TypeError, ValueError):
                    weight = 0.0
                if weight > 0:
                    mechanism_counter[(parent_label, canonical_label)] += weight

            canonical_mechanism_subcategories = [
                {"parent_label": parent_label, "label": label, "weight": weight}
                for (parent_label, label), weight in sorted(
                    mechanism_counter.items(),
                    key=lambda pair: (-pair[1], pair[0][0], pair[0][1]),
                )
            ]
            mechanism_total_weight = sum(item["weight"] for item in canonical_mechanism_subcategories)
            if mechanism_total_weight > 0:
                for item in canonical_mechanism_subcategories:
                    item["weight"] = item["weight"] / mechanism_total_weight

            mapped_row = {
                **row,
                "canonical_primary_failure_modes": canonical_primary,
                "canonical_secondary_failure_modes": canonical_secondary,
                "canonical_weighted_failure_modes": canonical_weighted_failure_modes,
                "canonical_mechanism_subcategories": canonical_mechanism_subcategories,
            }
            out.write(json.dumps(mapped_row, ensure_ascii=False) + "\n")
            remapped.append(mapped_row)
    return remapped


def top_modes(rows: list[dict[str, Any]], field_name: str, top_k: int = 15) -> list[dict[str, Any]]:
    counter = Counter()
    sample_ids_by_mode: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        if row.get("analysis_status") != "ok":
            continue
        for label in row.get(field_name, []):
            counter[label] += 1
            if len(sample_ids_by_mode[label]) < 5:
                sample_ids_by_mode[label].append(row["sample_id"])
    return [
        {
            "mode": label,
            "count": count,
            "representative_sample_ids": sample_ids_by_mode[label],
        }
        for label, count in counter.most_common(top_k)
    ]


def top_weighted_modes(
    rows: list[dict[str, Any]],
    field_name: str,
    top_k: int = 15,
) -> list[dict[str, Any]]:
    counter: Counter[str] = Counter()
    coverage_counter: Counter[str] = Counter()
    sample_ids_by_mode: dict[str, list[str]] = defaultdict(list)

    for row in rows:
        if row.get("analysis_status") != "ok":
            continue
        seen_in_row: set[str] = set()
        for item in row.get(field_name, []):
            if not isinstance(item, dict):
                continue
            label = str(item.get("label") or "").strip()
            if not label:
                continue
            try:
                weight = float(item.get("weight", 0.0))
            except (TypeError, ValueError):
                weight = 0.0
            if weight <= 0:
                continue

            parent_label = str(item.get("parent_label") or "").strip()
            key = f"{parent_label}::{label}" if parent_label else label
            counter[key] += weight
            if key not in seen_in_row:
                coverage_counter[key] += 1
                seen_in_row.add(key)
                if len(sample_ids_by_mode[key]) < 5:
                    sample_ids_by_mode[key].append(row["sample_id"])

    results: list[dict[str, Any]] = []
    for key, weight in counter.most_common(top_k):
        if "::" in key:
            parent_label, mode_label = key.split("::", 1)
        else:
            parent_label, mode_label = "", key
        row = {
            "mode": mode_label,
            "weighted_count": round(weight, 4),
            "row_coverage": coverage_counter[key],
            "representative_sample_ids": sample_ids_by_mode[key],
        }
        if parent_label:
            row["parent_label"] = parent_label
        results.append(row)
    return results


def counts_by_dimension(rows: list[dict[str, Any]], dimension: str) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for row in rows:
        dimension_value = str(row.get(dimension) or "unknown")
        result[dimension_value]["total"] += 1
        if row.get("analysis_status") == "ok":
            result[dimension_value]["analysis_ok"] += 1
        if row.get("reflection_status") == "ok":
            result[dimension_value]["reflection_ok"] += 1
        if row.get("reflection_explanation_missing") or row.get("analysis_status") == "missing_reflection_explanation":
            result[dimension_value]["missing_reflection_explanation"] += 1
        for label in row.get("canonical_primary_failure_modes", []):
            result[dimension_value][f"primary::{label}"] += 1
        for item in row.get("canonical_weighted_failure_modes", []):
            label = str(item.get("label") or "").strip()
            if not label:
                continue
            try:
                weight = float(item.get("weight", 0.0))
            except (TypeError, ValueError):
                weight = 0.0
            if weight > 0:
                result[dimension_value][f"weighted_failure::{label}"] += weight
        for item in row.get("mechanism_top_levels", []):
            label = normalize_mechanism_top_level_label(item.get("label"))
            if not label:
                continue
            try:
                weight = float(item.get("weight", 0.0))
            except (TypeError, ValueError):
                weight = 0.0
            if weight > 0:
                result[dimension_value][f"mechanism_top::{label}"] += weight
        for item in row.get("canonical_mechanism_subcategories", []):
            parent_label = normalize_mechanism_top_level_label(item.get("parent_label"))
            label = str(item.get("label") or "").strip()
            if not parent_label or not label:
                continue
            try:
                weight = float(item.get("weight", 0.0))
            except (TypeError, ValueError):
                weight = 0.0
            if weight > 0:
                result[dimension_value][f"mechanism_sub::{parent_label}::{label}"] += weight
    return {
        key: {
            metric: round(value, 4) if isinstance(value, float) and not float(value).is_integer() else int(value)
            for metric, value in sorted(metrics.items())
        }
        for key, metrics in sorted(result.items())
    }


def build_report_json(
    rows: list[dict[str, Any]],
    canonical_modes: list[dict[str, Any]],
    canonical_mechanism_subcategory_modes: list[dict[str, Any]],
) -> dict[str, Any]:
    total_rows = len(rows)
    reflection_ok = sum(1 for row in rows if row.get("reflection_status") == "ok")
    analysis_ok = sum(1 for row in rows if row.get("analysis_status") == "ok")
    missing_reflection = sum(
        1 for row in rows if row.get("reflection_explanation_missing") or row.get("analysis_status") == "missing_reflection_explanation"
    )
    llm_errors = sum(1 for row in rows if row.get("analysis_status") == "llm_error")
    multi_failure_mode_rows = sum(
        1
        for row in rows
        if row.get("analysis_status") == "ok" and len(row.get("canonical_weighted_failure_modes", [])) > 1
    )
    multi_mechanism_rows = sum(
        1
        for row in rows
        if row.get("analysis_status") == "ok" and len(row.get("mechanism_top_levels", [])) > 1
    )

    return {
        "generated_at": datetime.now().isoformat(),
        "summary": {
            "total_rows": total_rows,
            "reflection_ok": reflection_ok,
            "analysis_ok": analysis_ok,
            "missing_reflection_explanation": missing_reflection,
            "analysis_llm_error": llm_errors,
            "rows_with_multiple_weighted_failure_modes": multi_failure_mode_rows,
            "rows_with_multiple_mechanism_top_levels": multi_mechanism_rows,
        },
        "canonical_mode_count": len(canonical_modes),
        "canonical_mechanism_subcategory_mode_count": len(canonical_mechanism_subcategory_modes),
        "top_primary_modes": top_modes(rows, "canonical_primary_failure_modes"),
        "top_secondary_modes": top_modes(rows, "canonical_secondary_failure_modes"),
        "top_weighted_failure_modes": top_weighted_modes(rows, "canonical_weighted_failure_modes"),
        "top_mechanism_top_levels": top_weighted_modes(rows, "mechanism_top_levels"),
        "top_mechanism_subcategories": top_weighted_modes(rows, "canonical_mechanism_subcategories"),
        "by_strategy": counts_by_dimension(rows, "strategy"),
        "by_model": counts_by_dimension(rows, "model"),
        "by_difficulty": counts_by_dimension(rows, "difficulty"),
        "by_db": counts_by_dimension(rows, "db_id"),
        "canonical_modes": canonical_modes,
        "canonical_mechanism_subcategory_modes": canonical_mechanism_subcategory_modes,
    }


def build_stage_d_prompts(report_json: dict[str, Any]) -> tuple[str, str]:
    system_prompt = """You are writing a factual NL2SQL failure analysis report.

Rules:
1. Use only the provided statistics and representative examples.
2. Facts first, recommendations second.
3. Keep the recommendations specific to the observed failure modes.
4. Return markdown only."""
    compact_report = {
        "summary": report_json["summary"],
        "top_primary_modes": report_json["top_primary_modes"][:12],
        "top_weighted_failure_modes": report_json["top_weighted_failure_modes"][:12],
        "top_mechanism_top_levels": report_json["top_mechanism_top_levels"][:12],
        "top_mechanism_subcategories": report_json["top_mechanism_subcategories"][:12],
        "by_strategy": report_json["by_strategy"],
        "by_model": report_json["by_model"],
        "by_difficulty": report_json["by_difficulty"],
    }
    user_prompt = f"""Write a concise markdown report with these sections:
1. Coverage
2. Weighted Failure Modes
3. Mechanism Categories
4. Strategy Differences
5. Model Differences
6. Difficulty Differences
7. Recommended Next Fixes

Statistics:
{json.dumps(compact_report, ensure_ascii=False, indent=2)}"""
    return system_prompt, user_prompt


def write_markdown_report(
    report_json: dict[str, Any],
    llm_client: UnifiedLLMClient,
    output_path: Path,
    skip_llm_summary: bool,
) -> None:
    if skip_llm_summary:
        lines = [
            "# Reflection 完整分析报告",
            "",
            "## Coverage",
            json.dumps(report_json["summary"], ensure_ascii=False, indent=2),
            "",
            "## Top Weighted Failure Modes",
            json.dumps(report_json["top_weighted_failure_modes"], ensure_ascii=False, indent=2),
            "",
            "## Top Mechanism Categories",
            json.dumps(report_json["top_mechanism_top_levels"], ensure_ascii=False, indent=2),
        ]
        output_path.write_text("\n".join(lines), encoding="utf-8")
        return

    system_prompt, user_prompt = build_stage_d_prompts(report_json)
    response = llm_client.generate(system_prompt, user_prompt, temperature=0.0)
    output_path.write_text(response.text, encoding="utf-8")


def run_reflection_analysis_rows(
    *,
    rows: list[dict[str, Any]],
    config: dict[str, Any],
    path_config: dict[str, Any],
    output_dir: Path,
    analysis_model: str = DEFAULT_ANALYSIS_MODEL,
    max_workers: int | None = None,
    label_chunk_size: int = DEFAULT_LABEL_CHUNK_SIZE,
    resume: bool = False,
    skip_llm_summary: bool = True,
) -> dict[str, Any]:
    output_dir = ensure_output_dir(str(output_dir))

    sample_analysis_path = output_dir / "sample_analysis.jsonl"
    canonical_modes_path = output_dir / "canonical_modes.json"
    canonical_mechanism_modes_path = output_dir / "canonical_mechanism_subcategories.json"
    remapped_path = output_dir / "sample_analysis_canonical.jsonl"
    report_json_path = output_dir / "analysis_report.json"
    report_md_path = output_dir / "analysis_report.md"

    if not rows:
        empty_report = build_report_json([], [], [])
        sample_analysis_path.write_text("", encoding="utf-8")
        canonical_modes_path.write_text("[]", encoding="utf-8")
        canonical_mechanism_modes_path.write_text("[]", encoding="utf-8")
        remapped_path.write_text("", encoding="utf-8")
        report_json_path.write_text(json.dumps(empty_report, ensure_ascii=False, indent=2), encoding="utf-8")
        report_md_path.write_text("# Reflection 完整分析报告\n", encoding="utf-8")
        return {
            "output_dir": str(output_dir),
            "max_workers": 0,
            "sample_analysis_path": str(sample_analysis_path),
            "canonical_modes_path": str(canonical_modes_path),
            "canonical_mechanism_modes_path": str(canonical_mechanism_modes_path),
            "remapped_path": str(remapped_path),
            "report_json_path": str(report_json_path),
            "report_md_path": str(report_md_path),
            "summary": empty_report["summary"],
        }

    parsed_records = enrich_records(rows, path_config, config)
    llm_client = UnifiedLLMClient(model_name=analysis_model, config=config)
    resolved_max_workers = max_workers or get_concurrency_limit(analysis_model, False)

    sample_rows = analyze_samples(
        parsed_records,
        llm_client,
        sample_analysis_path,
        resume,
        resolved_max_workers,
    )
    canonical_modes = build_canonical_modes(
        sample_rows,
        llm_client,
        canonical_modes_path,
        label_chunk_size,
        resume,
    )
    canonical_mechanism_modes = build_grouped_canonical_modes(
        grouped_labels=collect_mechanism_subcategory_labels(sample_rows),
        llm_client=llm_client,
        output_path=canonical_mechanism_modes_path,
        chunk_size=label_chunk_size,
        resume=resume,
        context_label="mechanism subcategories",
    )
    remapped_rows = apply_canonical_modes(
        sample_rows,
        canonical_modes,
        canonical_mechanism_modes,
        remapped_path,
    )
    report_json = build_report_json(remapped_rows, canonical_modes, canonical_mechanism_modes)
    report_json_path.write_text(json.dumps(report_json, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(report_json, llm_client, report_md_path, skip_llm_summary)

    return {
        "output_dir": str(output_dir),
        "max_workers": resolved_max_workers,
        "sample_analysis_path": str(sample_analysis_path),
        "canonical_modes_path": str(canonical_modes_path),
        "canonical_mechanism_modes_path": str(canonical_mechanism_modes_path),
        "remapped_path": str(remapped_path),
        "report_json_path": str(report_json_path),
        "report_md_path": str(report_md_path),
        "summary": report_json["summary"],
    }


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    path_config = load_yaml(args.path_config)
    output_dir = ensure_output_dir(args.output_dir)
    error_resolver = HistoricalLogErrorResolver(args.config, args.path_config)

    if not args.input and not args.reports:
        raise ValueError("Either --input or --reports must be provided.")

    if args.reports:
        input_rows = load_rows_from_reports(args.reports, args.max_records, error_resolver=error_resolver)
    else:
        input_rows = read_jsonl(Path(args.input), args.max_records)
    result = run_reflection_analysis_rows(
        rows=input_rows,
        config=config,
        path_config=path_config,
        output_dir=output_dir,
        analysis_model=args.analysis_model,
        max_workers=args.max_workers,
        label_chunk_size=args.label_chunk_size,
        resume=args.resume,
        skip_llm_summary=args.skip_llm_summary,
    )

    print(
        json.dumps(
            {
                "input_path": args.input,
                "report_paths": args.reports,
                **result,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()