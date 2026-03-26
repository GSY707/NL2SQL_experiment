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
from src.scripts.run_batch_test import get_concurrency_limit


DEFAULT_ANALYSIS_MODEL = "gpt-4o-mini"
DEFAULT_LABEL_CHUNK_SIZE = 120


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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run LLM-assisted reflection analysis")
    parser.add_argument("--input", required=True, help="Reflection backfill JSONL input")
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
2. Name the first result-changing mistake as the primary failure mode.
3. Secondary failure modes are optional and should only be included if they independently matter.
4. Evidence must quote or closely paraphrase specific text from reflection, SQL mismatch, or evaluation_error.
5. Return strict JSON only. No markdown, no commentary.

Return this schema exactly:
{
  "summary": "...",
  "primary_failure_modes": ["..."],
  "secondary_failure_modes": ["..."],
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
    value = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return value or "uncategorized"


def normalize_label_key(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def ensure_list_of_strings(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    result: list[str] = []
    for value in values:
        text = str(value).strip()
        if text:
            result.append(text)
    return result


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

    return {
        "summary": str(payload.get("summary", "")).strip(),
        "primary_failure_modes": ensure_list_of_strings(payload.get("primary_failure_modes")),
        "secondary_failure_modes": ensure_list_of_strings(payload.get("secondary_failure_modes")),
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
        if identity != "::::":
            existing[identity] = row
    return existing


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
            "reflection_status": raw.get("status"),
            "reflection_error_message": raw.get("error_message"),
            "reflection_explanation": explanation,
        }

        if not explanation:
            return {
                **base_row,
                "analysis_status": "missing_reflection_explanation",
                "summary": "",
                "primary_failure_modes": [],
                "secondary_failure_modes": [],
                "evidence_spans": [],
                "minimal_fix_direction": "",
                "confidence": 0.0,
                "needs_human_review": True,
                "notes": raw.get("error_message") or "Reflection explanation missing.",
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
                "primary_failure_modes": [],
                "secondary_failure_modes": [],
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
3. Each canonical mode must have a short label and a clear definition.
4. Return strict JSON only.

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
    if output_path.exists() and resume:
        return json.loads(output_path.read_text(encoding="utf-8"))

    labels = sorted(
        {
            label
            for row in sample_rows
            if row.get("analysis_status") == "ok"
            for label in row.get("primary_failure_modes", []) + row.get("secondary_failure_modes", [])
        }
    )
    if not labels:
        output_path.write_text("[]", encoding="utf-8")
        return []

    first_pass_modes: list[dict[str, Any]] = []
    for label_chunk in chunk_list(labels, chunk_size):
        system_prompt, user_prompt = build_stage_b_prompts(label_chunk)
        response = llm_client.generate(system_prompt, user_prompt, temperature=0.0)
        payload = parse_json_response(response.text)
        first_pass_modes.extend(normalize_canonical_payload(payload))

    if len(first_pass_modes) <= chunk_size:
        merged_modes = merge_mode_definitions(first_pass_modes)
    else:
        second_pass_input = sorted({mode["canonical_label"] for mode in first_pass_modes})
        system_prompt, user_prompt = build_stage_b_prompts(second_pass_input)
        response = llm_client.generate(system_prompt, user_prompt, temperature=0.0)
        payload = parse_json_response(response.text)
        second_pass_modes = normalize_canonical_payload(payload)
        merged_modes = merge_second_pass_modes(first_pass_modes, second_pass_modes)

    output_path.write_text(json.dumps(merged_modes, ensure_ascii=False, indent=2), encoding="utf-8")
    return merged_modes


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
    output_path: Path,
) -> list[dict[str, Any]]:
    variant_map: dict[str, str] = {}
    for mode in canonical_modes:
        variant_map[normalize_label_key(mode["canonical_label"])] = mode["canonical_label"]
        for variant in mode.get("merged_variants", []):
            variant_map[normalize_label_key(variant)] = mode["canonical_label"]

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
            mapped_row = {
                **row,
                "canonical_primary_failure_modes": canonical_primary,
                "canonical_secondary_failure_modes": canonical_secondary,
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


def counts_by_dimension(rows: list[dict[str, Any]], dimension: str) -> dict[str, dict[str, int]]:
    result: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for row in rows:
        dimension_value = str(row.get(dimension) or "unknown")
        result[dimension_value]["total"] += 1
        if row.get("analysis_status") == "ok":
            result[dimension_value]["analysis_ok"] += 1
        if row.get("reflection_status") == "ok":
            result[dimension_value]["reflection_ok"] += 1
        if row.get("analysis_status") == "missing_reflection_explanation":
            result[dimension_value]["missing_reflection_explanation"] += 1
        for label in row.get("canonical_primary_failure_modes", []):
            result[dimension_value][f"primary::{label}"] += 1
    return {key: dict(value) for key, value in sorted(result.items())}


def build_report_json(rows: list[dict[str, Any]], canonical_modes: list[dict[str, Any]]) -> dict[str, Any]:
    total_rows = len(rows)
    reflection_ok = sum(1 for row in rows if row.get("reflection_status") == "ok")
    analysis_ok = sum(1 for row in rows if row.get("analysis_status") == "ok")
    missing_reflection = sum(
        1 for row in rows if row.get("analysis_status") == "missing_reflection_explanation"
    )
    llm_errors = sum(1 for row in rows if row.get("analysis_status") == "llm_error")

    return {
        "generated_at": datetime.now().isoformat(),
        "summary": {
            "total_rows": total_rows,
            "reflection_ok": reflection_ok,
            "analysis_ok": analysis_ok,
            "missing_reflection_explanation": missing_reflection,
            "analysis_llm_error": llm_errors,
        },
        "canonical_mode_count": len(canonical_modes),
        "top_primary_modes": top_modes(rows, "canonical_primary_failure_modes"),
        "top_secondary_modes": top_modes(rows, "canonical_secondary_failure_modes"),
        "by_strategy": counts_by_dimension(rows, "strategy"),
        "by_model": counts_by_dimension(rows, "model"),
        "by_difficulty": counts_by_dimension(rows, "difficulty"),
        "by_db": counts_by_dimension(rows, "db_id"),
        "canonical_modes": canonical_modes,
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
        "by_strategy": report_json["by_strategy"],
        "by_model": report_json["by_model"],
        "by_difficulty": report_json["by_difficulty"],
    }
    user_prompt = f"""Write a concise markdown report with these sections:
1. Coverage
2. Top Failure Modes
3. Strategy Differences
4. Model Differences
5. Difficulty Differences
6. Recommended Next Fixes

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
            "## Top Primary Modes",
            json.dumps(report_json["top_primary_modes"], ensure_ascii=False, indent=2),
        ]
        output_path.write_text("\n".join(lines), encoding="utf-8")
        return

    system_prompt, user_prompt = build_stage_d_prompts(report_json)
    response = llm_client.generate(system_prompt, user_prompt, temperature=0.0)
    output_path.write_text(response.text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    config = load_yaml(args.config)
    path_config = load_yaml(args.path_config)
    output_dir = ensure_output_dir(args.output_dir)

    input_rows = read_jsonl(Path(args.input), args.max_records)
    parsed_records = enrich_records(input_rows, path_config, config)

    llm_client = UnifiedLLMClient(model_name=args.analysis_model, config=config)
    max_workers = args.max_workers or get_concurrency_limit(args.analysis_model, False)

    sample_analysis_path = output_dir / "sample_analysis.jsonl"
    canonical_modes_path = output_dir / "canonical_modes.json"
    remapped_path = output_dir / "sample_analysis_canonical.jsonl"
    report_json_path = output_dir / "analysis_report.json"
    report_md_path = output_dir / "analysis_report.md"

    sample_rows = analyze_samples(
        parsed_records,
        llm_client,
        sample_analysis_path,
        args.resume,
        max_workers,
    )
    canonical_modes = build_canonical_modes(
        sample_rows,
        llm_client,
        canonical_modes_path,
        args.label_chunk_size,
        args.resume,
    )
    remapped_rows = apply_canonical_modes(sample_rows, canonical_modes, remapped_path)
    report_json = build_report_json(remapped_rows, canonical_modes)
    report_json_path.write_text(json.dumps(report_json, ensure_ascii=False, indent=2), encoding="utf-8")
    write_markdown_report(report_json, llm_client, report_md_path, args.skip_llm_summary)

    print(
        json.dumps(
            {
                "input_path": args.input,
                "output_dir": str(output_dir),
                "max_workers": max_workers,
                "sample_analysis_path": str(sample_analysis_path),
                "canonical_modes_path": str(canonical_modes_path),
                "remapped_path": str(remapped_path),
                "report_json_path": str(report_json_path),
                "report_md_path": str(report_md_path),
                "summary": report_json["summary"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()