"""Generate consolidated historical test reports and charts from raw experiment logs."""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.scripts.analyze_reflections_with_llm import DEFAULT_ANALYSIS_MODEL
from src.scripts.analysis_plot_automation import (
    discover_latest_analysis_dir,
    generate_reflection_analysis_artifacts,
)
from src.scripts.historical_log_error_support import HistoricalLogErrorResolver
from src.scripts.reporting_common import (
    MODEL_ELO,
    STRATEGY_COLOR_MAP,
    accuracy_to_perf_elo,
    format_model_name,
    format_strategy_name,
    setup_cjk_font,
)


setup_cjk_font()

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REPORTS_DIR = PROJECT_ROOT / "log" / "reports"
DEFAULT_EXPERIMENTS_DIR = PROJECT_ROOT / "log" / "experiments"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "report"
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "config.yaml"
DEFAULT_PATH_CONFIG = PROJECT_ROOT / "path.yaml"

DATASET_ORDER = ["spider", "bird", "cosql", "spider2"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="汇总全部历史测试日志，按最新样本记录生成固定报告与分析图",
    )
    parser.add_argument(
        "--reports-dir",
        default=str(DEFAULT_REPORTS_DIR),
        help="run_batch_test 生成的 JSON 报告目录，用于发现历史 log_path",
    )
    parser.add_argument(
        "--experiments-dir",
        default=str(DEFAULT_EXPERIMENTS_DIR),
        help="原始实验 JSONL 日志目录，会自动扫描历史 runner 日志",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="统一输出目录，默认写入项目根目录 report/",
    )
    parser.add_argument(
        "--config",
        default=str(DEFAULT_CONFIG_PATH),
        help="全局配置文件，用于旧日志兼容回填 evaluation",
    )
    parser.add_argument(
        "--paths",
        default=str(DEFAULT_PATH_CONFIG),
        help="路径配置文件，用于旧日志兼容回填 evaluation",
    )
    parser.add_argument(
        "--top-samples",
        type=int,
        default=30,
        help="每个数据集的难样本图最多展示多少条样本",
    )
    parser.add_argument(
        "--skip-backfill-evaluation",
        action="store_true",
        help="跳过旧日志缺失 evaluation 的补算逻辑，只使用日志原始字段",
    )
    parser.add_argument(
        "--analysis-source-dir",
        default=None,
        help="现有 reflection analysis 目录；不指定时自动从 log/reports 发现最新目录",
    )
    parser.add_argument(
        "--skip-reflection-analysis-charts",
        action="store_true",
        help="跳过对旧 reflection analysis 图集的自动重绘",
    )
    parser.add_argument(
        "--auto-complete-reflection-analysis",
        action="store_true",
        help="若失败样本缺少已完成的反思或 canonical 归因，则自动复用现有 backfill + LLM analysis 链路补齐",
    )
    parser.add_argument(
        "--auto-analysis-model",
        default=DEFAULT_ANALYSIS_MODEL,
        help="自动补跑归因时使用的分析模型",
    )
    parser.add_argument(
        "--auto-analysis-max-workers",
        type=int,
        default=None,
        help="自动补跑反思/归因时的最大并发",
    )
    parser.add_argument(
        "--auto-reflection-model-override",
        default=None,
        help="自动补跑 reflection 时统一覆盖原始实验模型",
    )
    parser.add_argument(
        "--auto-analysis-output-root",
        default=str(DEFAULT_REPORTS_DIR),
        help="自动补跑生成 analysis 目录的根路径，默认写入 log/reports/",
    )
    return parser.parse_args()


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def project_rel(path: Path | str) -> str:
    target = Path(path)
    try:
        return target.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return target.as_posix()


def resolve_workspace_path(path_like: str | Path) -> Path:
    path = Path(str(path_like))
    if path.is_absolute():
        return path
    return (PROJECT_ROOT / path).resolve()


def format_pct(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.2%}"


def format_number(value: int | float | None) -> str:
    if value is None:
        return "—"
    if isinstance(value, float):
        return f"{value:,.1f}"
    return f"{value:,}"


def format_counter_summary(values: dict[str, Any] | None) -> str:
    if not values:
        return "—"
    parts = [f"{key}: {values[key]}" for key in sorted(values.keys())]
    return ", ".join(parts) if parts else "—"


def looks_like_runner_log_path(path: Path) -> bool:
    name = path.name.lower()
    return any(name.startswith(f"{dataset}_") for dataset in DATASET_ORDER)


def extract_log_paths_from_report(report_path: Path) -> tuple[list[Path], int]:
    try:
        payload = load_json(report_path)
    except (OSError, json.JSONDecodeError):
        logger.warning("跳过无法解析的报告文件: %s", report_path)
        return [], 0

    if not isinstance(payload, list):
        return [], 0

    discovered: list[Path] = []
    with_log_path = 0
    for row in payload:
        if not isinstance(row, dict):
            continue
        log_path = row.get("log_path")
        if not log_path:
            continue
        with_log_path += 1
        discovered.append(resolve_workspace_path(str(log_path)))
    return discovered, with_log_path


def discover_candidate_logs(reports_dir: Path, experiments_dir: Path) -> dict[str, Any]:
    report_jsons = sorted(reports_dir.glob("e2e_test_report*.json")) if reports_dir.exists() else []
    report_logs: set[Path] = set()
    missing_report_logs: set[str] = set()
    report_rows_with_log_path = 0

    for report_json in report_jsons:
        discovered, count = extract_log_paths_from_report(report_json)
        report_rows_with_log_path += count
        for log_path in discovered:
            if log_path.exists():
                report_logs.add(log_path.resolve())
            else:
                missing_report_logs.add(project_rel(log_path))

    experiment_logs: set[Path] = set()
    if experiments_dir.exists():
        for path in experiments_dir.rglob("*.jsonl"):
            if looks_like_runner_log_path(path):
                experiment_logs.add(path.resolve())

    discovered_logs = sorted(report_logs | experiment_logs)
    return {
        "report_json_files": [project_rel(path) for path in report_jsons],
        "report_rows_with_log_path": report_rows_with_log_path,
        "report_discovered_logs": [project_rel(path) for path in sorted(report_logs)],
        "experiment_discovered_logs": [project_rel(path) for path in sorted(experiment_logs)],
        "missing_report_logs": sorted(missing_report_logs),
        "candidate_logs": discovered_logs,
    }


def parse_timestamp_value(timestamp_text: Any) -> float | None:
    if timestamp_text is None:
        return None
    text = str(timestamp_text).strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = f"{text[:-1]}+00:00"
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.timestamp()


def safe_int(value: Any) -> int:
    try:
        if value is None or value == "":
            return 0
        return int(value)
    except (TypeError, ValueError):
        return 0


def safe_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def is_experiment_record(row: dict[str, Any]) -> bool:
    required = ["dataset", "strategy", "model", "sample_id", "db_id", "question"]
    if any(not str(row.get(key) or "").strip() for key in required):
        return False

    output = row.get("output")
    if isinstance(output, dict):
        if any(key in output for key in ("predicted_sql", "final_answer_sql", "status", "metrics", "evaluation")):
            return True

    return any(key in row for key in ("predicted_sql", "status", "evaluation"))


def extract_predicted_sql(row: dict[str, Any]) -> str | None:
    output = row.get("output") or {}
    predicted = (
        output.get("predicted_sql")
        or output.get("final_answer_sql")
        or row.get("predicted_sql")
    )
    if predicted is None:
        return None
    text = str(predicted)
    return text if text.strip() else None


def maybe_get_sample(resolver: HistoricalLogErrorResolver | None, dataset: str, sample_id: str) -> Any | None:
    if resolver is None:
        return None
    try:
        return resolver.get_sample(dataset, sample_id)
    except Exception as exc:  # pragma: no cover - defensive path for real data only
        logger.warning("读取样本元信息失败 %s/%s: %s", dataset, sample_id, exc)
        return None


def normalize_experiment_record(
    row: dict[str, Any],
    *,
    log_path: Path,
    line_no: int,
    file_mtime: float,
    resolver: HistoricalLogErrorResolver | None,
) -> dict[str, Any] | None:
    if not is_experiment_record(row):
        return None

    dataset = str(row.get("dataset") or "").strip()
    strategy = str(row.get("strategy") or "").strip()
    model = str(row.get("model") or "").strip()
    sample_id = str(row.get("sample_id") or "").strip()
    if not all([dataset, strategy, model, sample_id]):
        return None

    output = row.get("output") or {}
    predicted_sql = extract_predicted_sql(row)
    status = str(output.get("status", row.get("status") or "unknown") or "unknown").strip()

    evaluation = output.get("evaluation") or row.get("evaluation") or {}
    if not isinstance(evaluation, dict):
        evaluation = {}
    execution_match = evaluation.get("execution_match")
    exact_match = evaluation.get("exact_match")

    if execution_match is None and resolver is not None:
        try:
            evaluation = resolver.get_or_compute_evaluation(row, dataset)
            execution_match = evaluation.get("execution_match")
            exact_match = evaluation.get("exact_match")
        except Exception as exc:  # pragma: no cover - defensive path for real data only
            logger.warning("旧日志补算 evaluation 失败 %s/%s/%s/%s: %s", dataset, strategy, model, sample_id, exc)

    metrics = output.get("metrics") if isinstance(output.get("metrics"), dict) else {}
    reflection = output.get("reflection") if isinstance(output.get("reflection"), dict) else {}
    reflection_metrics = reflection.get("metrics") if isinstance(reflection.get("metrics"), dict) else {}

    sample = None
    difficulty = row.get("difficulty")
    if difficulty is None or difficulty == "":
        sample = maybe_get_sample(resolver, dataset, sample_id)
        difficulty = sample.difficulty if sample is not None else None

    record_timestamp = parse_timestamp_value(row.get("timestamp"))
    observed_epoch = record_timestamp if record_timestamp is not None else file_mtime
    observed_at = datetime.fromtimestamp(observed_epoch, tz=timezone.utc).isoformat()

    main_input_tokens = safe_int(metrics.get("total_input_tokens"))
    main_output_tokens = safe_int(metrics.get("total_output_tokens"))
    main_thinking_tokens = safe_int(metrics.get("total_thinking_tokens"))
    reflection_input_tokens = safe_int(reflection_metrics.get("total_input_tokens"))
    reflection_output_tokens = safe_int(reflection_metrics.get("total_output_tokens"))
    reflection_thinking_tokens = safe_int(reflection_metrics.get("total_thinking_tokens"))

    quality_score = 0
    if isinstance(execution_match, bool):
        quality_score += 2
    if predicted_sql is not None:
        quality_score += 1
    if status == "success":
        quality_score += 1
    if difficulty:
        quality_score += 1

    return {
        "dataset": dataset,
        "strategy": strategy,
        "model": model,
        "sample_id": sample_id,
        "task_id": row.get("task_id"),
        "db_id": row.get("db_id"),
        "question": row.get("question"),
        "difficulty": difficulty,
        "status": status,
        "has_prediction": predicted_sql is not None,
        "execution_match": execution_match if isinstance(execution_match, bool) else None,
        "exact_match": exact_match if isinstance(exact_match, bool) else None,
        "main_input_tokens": main_input_tokens,
        "main_output_tokens": main_output_tokens,
        "main_thinking_tokens": main_thinking_tokens,
        "reflection_input_tokens": reflection_input_tokens,
        "reflection_output_tokens": reflection_output_tokens,
        "reflection_thinking_tokens": reflection_thinking_tokens,
        "total_input_tokens": main_input_tokens + reflection_input_tokens,
        "total_output_tokens": main_output_tokens + reflection_output_tokens,
        "total_thinking_tokens": main_thinking_tokens + reflection_thinking_tokens,
        "execution_time_ms": safe_float(metrics.get("execution_time_ms")),
        "timestamp": row.get("timestamp"),
        "observed_at": observed_at,
        "source_log": project_rel(log_path),
        "source_line": line_no,
        "_record_timestamp": record_timestamp,
        "_fallback_timestamp": file_mtime,
        "_quality_score": quality_score,
        "_raw_record": row,
    }


def should_replace_record(existing: dict[str, Any], candidate: dict[str, Any]) -> bool:
    existing_ts = existing.get("_record_timestamp")
    candidate_ts = candidate.get("_record_timestamp")

    if existing_ts is not None and candidate_ts is not None and existing_ts != candidate_ts:
        return candidate_ts > existing_ts
    if existing_ts is None and candidate_ts is not None:
        return True
    if existing_ts is not None and candidate_ts is None:
        return False

    existing_fallback = existing.get("_fallback_timestamp", 0)
    candidate_fallback = candidate.get("_fallback_timestamp", 0)
    if existing_ts is None and candidate_ts is None and existing_fallback != candidate_fallback:
        return candidate_fallback > existing_fallback

    existing_quality = safe_int(existing.get("_quality_score"))
    candidate_quality = safe_int(candidate.get("_quality_score"))
    if existing_quality != candidate_quality:
        return candidate_quality > existing_quality

    if existing.get("source_log") == candidate.get("source_log"):
        return safe_int(candidate.get("source_line")) >= safe_int(existing.get("source_line"))

    return str(candidate.get("source_log") or "") >= str(existing.get("source_log") or "")


def collect_latest_records(
    log_paths: list[Path],
    resolver: HistoricalLogErrorResolver | None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    latest_by_key: dict[tuple[str, str, str, str], dict[str, Any]] = {}
    total_lines = 0
    valid_lines = 0
    ignored_lines = 0
    corrupted_lines = 0
    valid_logs: list[str] = []
    ignored_logs: list[str] = []

    for log_path in log_paths:
        file_mtime = log_path.stat().st_mtime
        has_valid_record = False
        with log_path.open("r", encoding="utf-8") as handle:
            for line_no, line in enumerate(handle, start=1):
                total_lines += 1
                line = line.strip()
                if not line:
                    ignored_lines += 1
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    corrupted_lines += 1
                    continue
                if not isinstance(row, dict):
                    ignored_lines += 1
                    continue
                normalized = normalize_experiment_record(
                    row,
                    log_path=log_path,
                    line_no=line_no,
                    file_mtime=file_mtime,
                    resolver=resolver,
                )
                if normalized is None:
                    ignored_lines += 1
                    continue
                has_valid_record = True
                valid_lines += 1
                key = (
                    normalized["dataset"],
                    normalized["strategy"],
                    normalized["model"],
                    normalized["sample_id"],
                )
                existing = latest_by_key.get(key)
                if existing is None or should_replace_record(existing, normalized):
                    latest_by_key[key] = normalized

        if has_valid_record:
            valid_logs.append(project_rel(log_path))
        else:
            ignored_logs.append(project_rel(log_path))

    latest_records = sorted(
        latest_by_key.values(),
        key=lambda row: (row["dataset"], row["strategy"], row["model"], row["sample_id"]),
    )
    return latest_records, {
        "total_logs_scanned": len(log_paths),
        "valid_logs": valid_logs,
        "ignored_logs": ignored_logs,
        "total_lines": total_lines,
        "valid_lines": valid_lines,
        "ignored_lines": ignored_lines,
        "corrupted_lines": corrupted_lines,
        "latest_unique_records": len(latest_records),
    }


def classify_outcome(record: dict[str, Any]) -> str:
    if record.get("execution_match") is True:
        return "success"
    if record.get("status") != "success":
        return "failed"
    if not record.get("has_prediction"):
        return "failed"
    if record.get("execution_match") is False:
        return "failed"
    return "unknown"


def strip_internal_fields(record: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in record.items() if not key.startswith("_")}


def build_combo_summaries(latest_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in latest_records:
        grouped[(record["dataset"], record["strategy"], record["model"])].append(record)

    summaries: list[dict[str, Any]] = []
    for (dataset, strategy, model), records in grouped.items():
        outcomes = [classify_outcome(record) for record in records]
        total_samples = len(records)
        evaluated_samples = sum(isinstance(record.get("execution_match"), bool) for record in records)
        exact_evaluated_samples = sum(isinstance(record.get("exact_match"), bool) for record in records)
        success_samples = sum(record.get("execution_match") is True for record in records)
        failed_samples = sum(outcome == "failed" for outcome in outcomes)
        unknown_samples = sum(outcome == "unknown" for outcome in outcomes)
        exact_match_samples = sum(record.get("exact_match") is True for record in records)
        predicted_samples = sum(record.get("has_prediction") is True for record in records)

        execution_accuracy = success_samples / evaluated_samples if evaluated_samples else None
        exact_match_accuracy = exact_match_samples / exact_evaluated_samples if exact_evaluated_samples else None
        resolved_accuracy = success_samples / total_samples if total_samples else None
        coverage_rate = evaluated_samples / total_samples if total_samples else None

        difficulty_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for record in records:
            difficulty_groups[str(record.get("difficulty") or "unknown")].append(record)

        by_difficulty: dict[str, dict[str, Any]] = {}
        for difficulty, diff_records in sorted(difficulty_groups.items()):
            diff_evaluated = sum(isinstance(record.get("execution_match"), bool) for record in diff_records)
            diff_success = sum(record.get("execution_match") is True for record in diff_records)
            by_difficulty[difficulty] = {
                "total": len(diff_records),
                "evaluated": diff_evaluated,
                "execution_accuracy": round(diff_success / diff_evaluated, 4) if diff_evaluated else None,
                "resolved_accuracy": round(diff_success / len(diff_records), 4) if diff_records else None,
            }

        execution_time_values = [
            record["execution_time_ms"]
            for record in records
            if record.get("execution_time_ms") is not None
        ]
        latest_updated = max(record["observed_at"] for record in records)

        summaries.append(
            {
                "dataset": dataset,
                "strategy": strategy,
                "model": model,
                "total_samples": total_samples,
                "evaluated_samples": evaluated_samples,
                "success_samples": success_samples,
                "failed_samples": failed_samples,
                "unknown_samples": unknown_samples,
                "predicted_samples": predicted_samples,
                "execution_accuracy": round(execution_accuracy, 4) if execution_accuracy is not None else None,
                "exact_match_accuracy": round(exact_match_accuracy, 4) if exact_match_accuracy is not None else None,
                "resolved_accuracy": round(resolved_accuracy, 4) if resolved_accuracy is not None else None,
                "coverage_rate": round(coverage_rate, 4) if coverage_rate is not None else None,
                "avg_total_tokens": round(
                    sum(record.get("total_input_tokens", 0) + record.get("total_output_tokens", 0) for record in records)
                    / predicted_samples,
                    1,
                ) if predicted_samples else 0.0,
                "avg_execution_time_ms": round(sum(execution_time_values) / len(execution_time_values), 1)
                if execution_time_values else None,
                "total_input_tokens": sum(record.get("total_input_tokens", 0) for record in records),
                "total_output_tokens": sum(record.get("total_output_tokens", 0) for record in records),
                "total_thinking_tokens": sum(record.get("total_thinking_tokens", 0) for record in records),
                "task_ids": sorted({str(record.get("task_id")) for record in records if record.get("task_id")}),
                "latest_updated": latest_updated,
                "source_logs": sorted({record["source_log"] for record in records}),
                "by_difficulty": by_difficulty,
            }
        )

    return sorted(summaries, key=lambda row: (row["dataset"], row["strategy"], row["model"]))


def summarize_groups(combo_summaries: list[dict[str, Any]], key_field: str) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in combo_summaries:
        grouped[str(row.get(key_field) or "unknown")].append(row)

    summaries: list[dict[str, Any]] = []
    for key, rows in grouped.items():
        total_samples = sum(row.get("total_samples", 0) for row in rows)
        evaluated_samples = sum(row.get("evaluated_samples", 0) for row in rows)
        success_samples = sum(row.get("success_samples", 0) for row in rows)
        exact_evaluated_samples = sum(
            row.get("evaluated_samples", 0)
            for row in rows
            if row.get("exact_match_accuracy") is not None
        )
        exact_match_weighted_sum = sum(
            (row.get("exact_match_accuracy") or 0.0) * row.get("evaluated_samples", 0)
            for row in rows
            if row.get("exact_match_accuracy") is not None
        )
        predicted_samples = sum(row.get("predicted_samples", 0) for row in rows)
        total_tokens = sum(
            row.get("total_input_tokens", 0) + row.get("total_output_tokens", 0)
            for row in rows
        )
        avg_exec_time_values = [row.get("avg_execution_time_ms") for row in rows if row.get("avg_execution_time_ms") is not None]

        summaries.append(
            {
                key_field: key,
                "combo_count": len(rows),
                "datasets": sorted({row.get("dataset") for row in rows if row.get("dataset")}),
                "total_samples": total_samples,
                "evaluated_samples": evaluated_samples,
                "success_samples": success_samples,
                "execution_accuracy": round(success_samples / evaluated_samples, 4) if evaluated_samples else None,
                "resolved_accuracy": round(success_samples / total_samples, 4) if total_samples else None,
                "coverage_rate": round(evaluated_samples / total_samples, 4) if total_samples else None,
                "exact_match_accuracy": round(exact_match_weighted_sum / exact_evaluated_samples, 4)
                if exact_evaluated_samples else None,
                "avg_total_tokens": round(total_tokens / predicted_samples, 1) if predicted_samples else 0.0,
                "avg_execution_time_ms": round(sum(avg_exec_time_values) / len(avg_exec_time_values), 1)
                if avg_exec_time_values else None,
            }
        )

    return sorted(
        summaries,
        key=lambda row: (
            row.get("execution_accuracy") is None,
            -(row.get("execution_accuracy") or -1.0),
            -(row.get("coverage_rate") or 0.0),
            str(row.get(key_field) or ""),
        ),
    )


def build_sample_stats(latest_records: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in latest_records:
        grouped[(record["dataset"], record["sample_id"])].append(record)

    sample_stats_by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for (dataset, sample_id), records in grouped.items():
        known_records = [record for record in records if classify_outcome(record) != "unknown"]
        failure_count = sum(classify_outcome(record) == "failed" for record in known_records)
        success_count = sum(classify_outcome(record) == "success" for record in known_records)
        attempts = len(known_records)
        first_record = records[0]
        sample_stats_by_dataset[dataset].append(
            {
                "dataset": dataset,
                "sample_id": sample_id,
                "db_id": first_record.get("db_id"),
                "question": first_record.get("question"),
                "difficulty": first_record.get("difficulty"),
                "combo_count": len(records),
                "attempts": attempts,
                "successes": success_count,
                "failures": failure_count,
                "unknown": len(records) - attempts,
                "failure_rate": round(failure_count / attempts, 4) if attempts else None,
                "models": sorted({record["model"] for record in records}),
                "strategies": sorted({record["strategy"] for record in records}),
            }
        )

    for dataset, rows in sample_stats_by_dataset.items():
        rows.sort(
            key=lambda row: (
                row.get("failure_rate") is None,
                -(row.get("failure_rate") or -1.0),
                -row.get("failures", 0),
                -row.get("attempts", 0),
                row.get("sample_id") or "",
            )
        )
    return dict(sample_stats_by_dataset)


def strategy_color(strategy: str) -> str:
    return STRATEGY_COLOR_MAP.get(strategy, "#667085")


def save_figure(fig: plt.Figure, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def reset_output_dir(path: Path) -> None:
    if path.exists():
        for child in path.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    path.mkdir(parents=True, exist_ok=True)


def plot_overall_ranking(
    rows: list[dict[str, Any]],
    *,
    label_field: str,
    title: str,
    output_path: Path,
) -> None:
    if not rows:
        return

    top_rows = rows[:12]
    labels: list[str] = []
    values: list[float] = []
    for row in reversed(top_rows):
        raw_label = str(row.get(label_field) or "")
        label = format_strategy_name(raw_label) if label_field == "strategy" else format_model_name(raw_label)
        labels.append(label)
        values.append((row.get("execution_accuracy") or 0.0) * 100.0)

    fig, ax = plt.subplots(figsize=(10, max(4.5, len(labels) * 0.45)))
    colors = [strategy_color(str(row.get(label_field) or "")) for row in reversed(top_rows)]
    bars = ax.barh(labels, values, color=colors)
    ax.set_title(title)
    ax.set_xlabel("Execution Accuracy (%)")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    for bar, row in zip(bars, reversed(top_rows)):
        coverage = row.get("coverage_rate")
        ax.text(
            bar.get_width() + 1.0,
            bar.get_y() + bar.get_height() / 2,
            f"覆盖 {format_pct(coverage)} | 样本 {row.get('total_samples', 0)}",
            va="center",
            fontsize=9,
        )
    save_figure(fig, output_path)


def plot_accuracy_heatmap(dataset: str, rows: list[dict[str, Any]], output_path: Path) -> bool:
    valid_rows = [row for row in rows if row.get("execution_accuracy") is not None]
    if not valid_rows:
        return False

    models = sorted(
        {row["model"] for row in valid_rows},
        key=lambda name: (
            MODEL_ELO.get(name) is None,
            MODEL_ELO.get(name) if MODEL_ELO.get(name) is not None else 999999,
            format_model_name(name),
        ),
    )
    strategies = sorted(
        {row["strategy"] for row in valid_rows},
        key=lambda name: (
            -np.mean([item.get("execution_accuracy") or 0.0 for item in valid_rows if item["strategy"] == name]),
            format_strategy_name(name),
        ),
    )

    matrix = np.full((len(strategies), len(models)), np.nan)
    coverage = np.full((len(strategies), len(models)), np.nan)
    row_lookup = {(row["strategy"], row["model"]): row for row in valid_rows}
    for row_idx, strategy in enumerate(strategies):
        for col_idx, model in enumerate(models):
            row = row_lookup.get((strategy, model))
            if row is None:
                continue
            matrix[row_idx, col_idx] = (row.get("execution_accuracy") or 0.0) * 100.0
            coverage[row_idx, col_idx] = (row.get("coverage_rate") or 0.0) * 100.0

    fig, ax = plt.subplots(figsize=(max(8, len(models) * 1.7), max(4.5, len(strategies) * 0.9)))
    image = ax.imshow(np.ma.masked_invalid(matrix), cmap="YlGnBu", vmin=0, vmax=100, aspect="auto")
    ax.set_title(f"{dataset.upper()} 最新历史汇总热力图")
    ax.set_xticks(np.arange(len(models)))
    ax.set_xticklabels([format_model_name(model) for model in models], rotation=30, ha="right")
    ax.set_yticks(np.arange(len(strategies)))
    ax.set_yticklabels([format_strategy_name(strategy) for strategy in strategies])

    for row_idx in range(len(strategies)):
        for col_idx in range(len(models)):
            if np.isnan(matrix[row_idx, col_idx]):
                ax.text(col_idx, row_idx, "—", ha="center", va="center", color="#98a2b3")
                continue
            text = f"{matrix[row_idx, col_idx]:.1f}\nC{coverage[row_idx, col_idx]:.0f}%"
            ax.text(col_idx, row_idx, text, ha="center", va="center", fontsize=9, color="#101828")

    colorbar = fig.colorbar(image, ax=ax)
    colorbar.set_label("Execution Accuracy (%)")
    save_figure(fig, output_path)
    return True


def plot_dataset_leaderboard(dataset: str, rows: list[dict[str, Any]], output_path: Path) -> bool:
    valid_rows = [row for row in rows if row.get("execution_accuracy") is not None]
    if not valid_rows:
        return False

    ranked = sorted(
        valid_rows,
        key=lambda row: (
            -(row.get("execution_accuracy") or -1.0),
            -(row.get("coverage_rate") or 0.0),
            format_strategy_name(row["strategy"]),
            format_model_name(row["model"]),
        ),
    )
    labels = [f"{format_strategy_name(row['strategy'])} | {format_model_name(row['model'])}" for row in reversed(ranked)]
    values = [(row.get("execution_accuracy") or 0.0) * 100.0 for row in reversed(ranked)]
    colors = [strategy_color(row["strategy"]) for row in reversed(ranked)]

    fig, ax = plt.subplots(figsize=(12, max(5, len(ranked) * 0.5)))
    bars = ax.barh(labels, values, color=colors)
    ax.set_title(f"{dataset.upper()} 排名榜")
    ax.set_xlabel("Execution Accuracy (%)")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    for bar, row in zip(bars, reversed(ranked)):
        ax.text(
            bar.get_width() + 1.0,
            bar.get_y() + bar.get_height() / 2,
            f"覆盖 {format_pct(row.get('coverage_rate'))} | 样本 {row.get('total_samples')}",
            va="center",
            fontsize=9,
        )
    save_figure(fig, output_path)
    return True


def plot_dataset_elo(dataset: str, rows: list[dict[str, Any]], output_path: Path) -> bool:
    valid_rows = [
        row for row in rows
        if row.get("execution_accuracy") is not None and MODEL_ELO.get(row["model"]) is not None
    ]
    if not valid_rows:
        return False

    strategy_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in valid_rows:
        strategy_groups[row["strategy"]].append(row)

    fig, ax = plt.subplots(figsize=(10, 6))
    for strategy, strategy_rows in sorted(strategy_groups.items(), key=lambda item: format_strategy_name(item[0])):
        sorted_rows = sorted(strategy_rows, key=lambda row: MODEL_ELO.get(row["model"]) or 0.0)
        x = [MODEL_ELO.get(row["model"]) or 0.0 for row in sorted_rows]
        y = [accuracy_to_perf_elo(row.get("execution_accuracy") or 0.0) for row in sorted_rows]
        ax.plot(x, y, marker="o", linewidth=2, label=format_strategy_name(strategy), color=strategy_color(strategy))
        for row, x_value, y_value in zip(sorted_rows, x, y):
            ax.annotate(
                format_model_name(row["model"]),
                (x_value, y_value),
                textcoords="offset points",
                xytext=(6, 5),
                fontsize=8,
            )

    ax.set_title(f"{dataset.upper()} Arena ELO vs NL2SQL ELO")
    ax.set_xlabel("Arena ELO")
    ax.set_ylabel("NL2SQL ELO")
    ax.grid(linestyle="--", alpha=0.3)
    ax.legend(frameon=False)
    save_figure(fig, output_path)
    return True


def plot_dataset_efficiency(dataset: str, rows: list[dict[str, Any]], output_path: Path) -> bool:
    valid_rows = [
        row for row in rows
        if row.get("execution_accuracy") is not None and (row.get("avg_total_tokens") or 0.0) > 0
    ]
    if not valid_rows:
        return False

    fig, ax = plt.subplots(figsize=(10, 6))
    for row in valid_rows:
        x = row.get("avg_total_tokens") or 0.0
        y = (row.get("execution_accuracy") or 0.0) * 100.0
        ax.scatter(x, y, s=80, color=strategy_color(row["strategy"]), alpha=0.8)
        ax.annotate(
            f"{format_strategy_name(row['strategy'])}\n{format_model_name(row['model'])}",
            (x, y),
            textcoords="offset points",
            xytext=(6, 5),
            fontsize=8,
        )

    ax.set_xscale("log")
    ax.set_title(f"{dataset.upper()} 准确率 / Token 效率图")
    ax.set_xlabel("Average Total Tokens Per Predicted Sample (log)")
    ax.set_ylabel("Execution Accuracy (%)")
    ax.grid(linestyle="--", alpha=0.3)
    save_figure(fig, output_path)
    return True


def plot_hardest_samples(dataset: str, rows: list[dict[str, Any]], output_path: Path, top_n: int) -> bool:
    valid_rows = [row for row in rows if row.get("failure_rate") is not None and row.get("attempts", 0) > 0]
    if not valid_rows:
        return False

    ranked = valid_rows[:top_n]
    labels = [row["sample_id"] for row in reversed(ranked)]
    values = [(row.get("failure_rate") or 0.0) * 100.0 for row in reversed(ranked)]

    fig, ax = plt.subplots(figsize=(11, max(5, len(ranked) * 0.38)))
    bars = ax.barh(labels, values, color="#d92d20")
    ax.set_title(f"{dataset.upper()} 难样本 Top {len(ranked)}")
    ax.set_xlabel("Failure Rate (%)")
    ax.set_xlim(0, 100)
    ax.grid(axis="x", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    for bar, row in zip(bars, reversed(ranked)):
        ax.text(
            bar.get_width() + 1.0,
            bar.get_y() + bar.get_height() / 2,
            f"{row.get('failures', 0)}/{row.get('attempts', 0)}",
            va="center",
            fontsize=9,
        )
    save_figure(fig, output_path)
    return True


def plot_error_concentration(dataset: str, rows: list[dict[str, Any]], output_path: Path) -> bool:
    positive_rows = [row for row in rows if row.get("failures", 0) > 0]
    if not positive_rows:
        return False

    failures = np.asarray([row.get("failures", 0) for row in positive_rows], dtype=float)
    failures.sort()
    failures = failures[::-1]
    sample_share = np.arange(1, len(failures) + 1, dtype=float) / len(failures) * 100.0
    failure_share = np.cumsum(failures) / failures.sum() * 100.0

    fig, ax = plt.subplots(figsize=(8.5, 6))
    ax.plot(sample_share, failure_share, linewidth=2.5, color="#175cd3")
    ax.plot([0, 100], [0, 100], linestyle="--", color="#98a2b3")
    ax.set_title(f"{dataset.upper()} 错误集中度")
    ax.set_xlabel("Top Samples Share (%)")
    ax.set_ylabel("Covered Failures Share (%)")
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.grid(linestyle="--", alpha=0.3)
    save_figure(fig, output_path)
    return True


def generate_all_charts(
    output_dir: Path,
    combo_summaries: list[dict[str, Any]],
    strategy_summaries: list[dict[str, Any]],
    model_summaries: list[dict[str, Any]],
    sample_stats_by_dataset: dict[str, list[dict[str, Any]]],
    top_samples: int,
) -> list[dict[str, str]]:
    charts_dir = output_dir / "charts"
    reset_output_dir(charts_dir)
    chart_manifest: list[dict[str, str]] = []

    overall_strategy_path = charts_dir / "overall_strategy_ranking.png"
    plot_overall_ranking(
        strategy_summaries,
        label_field="strategy",
        title="策略总榜",
        output_path=overall_strategy_path,
    )
    chart_manifest.append({
        "name": "overall_strategy_ranking",
        "path": project_rel(overall_strategy_path),
        "description": "按 execution accuracy 排序的策略总榜",
    })

    overall_model_path = charts_dir / "overall_model_ranking.png"
    plot_overall_ranking(
        model_summaries,
        label_field="model",
        title="模型总榜",
        output_path=overall_model_path,
    )
    chart_manifest.append({
        "name": "overall_model_ranking",
        "path": project_rel(overall_model_path),
        "description": "按 execution accuracy 排序的模型总榜",
    })

    rows_by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in combo_summaries:
        rows_by_dataset[row["dataset"]].append(row)

    for dataset in sorted(rows_by_dataset.keys(), key=lambda name: (DATASET_ORDER.index(name) if name in DATASET_ORDER else 999, name)):
        dataset_rows = rows_by_dataset[dataset]
        chart_specs = [
            (
                "accuracy_heatmap",
                charts_dir / f"accuracy_heatmap_{dataset}.png",
                "模型 x 策略 准确率热力图",
                lambda path: plot_accuracy_heatmap(dataset, dataset_rows, path),
            ),
            (
                "leaderboard",
                charts_dir / f"leaderboard_{dataset}.png",
                "当前最新历史汇总排名榜",
                lambda path: plot_dataset_leaderboard(dataset, dataset_rows, path),
            ),
            (
                "elo",
                charts_dir / f"elo_{dataset}.png",
                "Arena ELO 与 NL2SQL ELO 对照图",
                lambda path: plot_dataset_elo(dataset, dataset_rows, path),
            ),
            (
                "efficiency",
                charts_dir / f"efficiency_{dataset}.png",
                "准确率与 token 效率散点图",
                lambda path: plot_dataset_efficiency(dataset, dataset_rows, path),
            ),
            (
                "hardest_samples",
                charts_dir / f"hardest_samples_{dataset}.png",
                "难样本失败率排行",
                lambda path: plot_hardest_samples(dataset, sample_stats_by_dataset.get(dataset, []), path, top_samples),
            ),
            (
                "error_concentration",
                charts_dir / f"error_concentration_{dataset}.png",
                "错误集中度曲线",
                lambda path: plot_error_concentration(dataset, sample_stats_by_dataset.get(dataset, []), path),
            ),
        ]

        for name, path, description, factory in chart_specs:
            if factory(path):
                chart_manifest.append(
                    {
                        "name": f"{dataset}_{name}",
                        "path": project_rel(path),
                        "description": f"{dataset}: {description}",
                    }
                )

    return chart_manifest


def generate_markdown_report(
    *,
    generated_at: str,
    discovery: dict[str, Any],
    scan_summary: dict[str, Any],
    combo_summaries: list[dict[str, Any]],
    strategy_summaries: list[dict[str, Any]],
    model_summaries: list[dict[str, Any]],
    sample_stats_by_dataset: dict[str, list[dict[str, Any]]],
    chart_manifest: list[dict[str, str]],
    reflection_analysis: dict[str, Any] | None,
) -> str:
    lines = [
        "# NL2SQL 历史测试汇总报告",
        "",
        f"生成时间: {generated_at}",
        "",
        "## 汇总规则",
        "",
        "- 去重键: dataset + strategy + model + sample_id。",
        "- 同一条测试出现多次时，优先使用时间更晚且信息更完整的记录。",
        "- 旧日志缺失 evaluation 时，会尝试基于当前评估器补算 execution / exact match。",
        "",
        "## 总览",
        "",
        "| 指标 | 值 |",
        "|------|----|",
        f"| 扫描日志文件数 | {scan_summary.get('total_logs_scanned', 0)} |",
        f"| 有效实验日志数 | {len(scan_summary.get('valid_logs', []))} |",
        f"| 候选报告 JSON 数 | {len(discovery.get('report_json_files', []))} |",
        f"| JSONL 总行数 | {scan_summary.get('total_lines', 0)} |",
        f"| 有效实验记录数 | {scan_summary.get('valid_lines', 0)} |",
        f"| 损坏行数 | {scan_summary.get('corrupted_lines', 0)} |",
        f"| 最新唯一测试记录数 | {scan_summary.get('latest_unique_records', 0)} |",
        "",
        "## 策略总榜",
        "",
        "| 策略 | 执行准确率 | 有效准确率 | 覆盖率 | 样本数 | 平均 Tokens |",
        "|------|------------|------------|--------|--------|-------------|",
    ]

    for row in strategy_summaries:
        lines.append(
            f"| {format_strategy_name(str(row.get('strategy') or ''))} | {format_pct(row.get('execution_accuracy'))} | "
            f"{format_pct(row.get('resolved_accuracy'))} | {format_pct(row.get('coverage_rate'))} | "
            f"{row.get('total_samples', 0)} | {format_number(row.get('avg_total_tokens'))} |"
        )

    lines.extend([
        "",
        "## 模型总榜",
        "",
        "| 模型 | 执行准确率 | 有效准确率 | 覆盖率 | 样本数 | 平均 Tokens |",
        "|------|------------|------------|--------|--------|-------------|",
    ])
    for row in model_summaries:
        lines.append(
            f"| {format_model_name(str(row.get('model') or ''))} | {format_pct(row.get('execution_accuracy'))} | "
            f"{format_pct(row.get('resolved_accuracy'))} | {format_pct(row.get('coverage_rate'))} | "
            f"{row.get('total_samples', 0)} | {format_number(row.get('avg_total_tokens'))} |"
        )

    combo_rows_by_dataset: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in combo_summaries:
        combo_rows_by_dataset[row["dataset"]].append(row)

    for dataset in sorted(combo_rows_by_dataset.keys(), key=lambda name: (DATASET_ORDER.index(name) if name in DATASET_ORDER else 999, name)):
        lines.extend([
            "",
            f"## {dataset.upper()}",
            "",
            "| 策略 | 模型 | 执行准确率 | 有效准确率 | 覆盖率 | 样本数 | 平均 Tokens | 平均耗时(ms) |",
            "|------|------|------------|------------|--------|--------|-------------|--------------|",
        ])
        dataset_rows = sorted(
            combo_rows_by_dataset[dataset],
            key=lambda row: (
                row.get("execution_accuracy") is None,
                -(row.get("execution_accuracy") or -1.0),
                format_strategy_name(row["strategy"]),
                format_model_name(row["model"]),
            ),
        )
        for row in dataset_rows:
            lines.append(
                f"| {format_strategy_name(row['strategy'])} | {format_model_name(row['model'])} | "
                f"{format_pct(row.get('execution_accuracy'))} | {format_pct(row.get('resolved_accuracy'))} | "
                f"{format_pct(row.get('coverage_rate'))} | {row.get('total_samples', 0)} | "
                f"{format_number(row.get('avg_total_tokens'))} | {format_number(row.get('avg_execution_time_ms'))} |"
            )

        sample_rows = sample_stats_by_dataset.get(dataset, [])[:10]
        if sample_rows:
            lines.extend([
                "",
                "最难样本 Top 10:",
                "",
                "| Sample ID | 难度 | 失败率 | 失败/尝试 | 数据库 |",
                "|-----------|------|--------|-----------|--------|",
            ])
            for row in sample_rows:
                lines.append(
                    f"| {row.get('sample_id', '')} | {row.get('difficulty') or 'unknown'} | "
                    f"{format_pct(row.get('failure_rate'))} | {row.get('failures', 0)}/{row.get('attempts', 0)} | "
                    f"{row.get('db_id', '')} |"
                )

    lines.extend([
        "",
        "## 图表清单",
        "",
        "| 图表 | 说明 |",
        "|------|------|",
    ])
    for chart in chart_manifest:
        lines.append(f"| {chart['path']} | {chart['description']} |")

    if reflection_analysis is not None:
        lines.extend([
            "",
            "## 错误分析图自动化",
            "",
            "| 项目 | 值 |",
            "|------|----|",
            f"| 状态 | {reflection_analysis.get('status', 'unknown')} |",
            f"| 来源目录 | {reflection_analysis.get('source_dir', '—')} |",
            f"| Manifest | {reflection_analysis.get('manifest_path', '—')} |",
            f"| 错误记录 | {reflection_analysis.get('error_records_path', '—')} |",
            f"| 数据集覆盖 | {', '.join(reflection_analysis.get('datasets', [])) or '—'} |",
            f"| 失败记录数 | {reflection_analysis.get('failed_record_count', '—')} |",
            f"| 错误大类归因来源 | {format_counter_summary(reflection_analysis.get('family_source_counts'))} |",
            f"| 高层机制归因来源 | {format_counter_summary(reflection_analysis.get('mechanism_source_counts'))} |",
        ])
        auto_completion = reflection_analysis.get("auto_completion") or {}
        if auto_completion:
            lines.append(f"| 自动补跑状态 | {auto_completion.get('status', 'unknown')} |")
            if auto_completion.get("generated_dir"):
                lines.append(f"| 自动补跑目录 | {auto_completion.get('generated_dir')} |")
            if auto_completion.get("missing_failed_records_before") is not None:
                lines.append(f"| 自动补跑前缺失失败记录数 | {auto_completion.get('missing_failed_records_before')} |")
        canonical_paths = reflection_analysis.get("canonical_paths") or []
        if canonical_paths:
            lines.append(f"| Canonical 分析输入 | {'; '.join(canonical_paths)} |")
        if reflection_analysis.get("by_dataset"):
            lines.extend([
                "",
                "按数据集覆盖: ",
                "",
                "| 数据集 | 失败记录数 | 错误大类归因来源 | 高层机制归因来源 |",
                "|------|------------|------------------|------------------|",
            ])
            for item in reflection_analysis["by_dataset"]:
                lines.append(
                    f"| {str(item.get('dataset') or '').upper()} | {item.get('failed_records', 0)} | "
                    f"{format_counter_summary(item.get('family_source_counts'))} | "
                    f"{format_counter_summary(item.get('mechanism_source_counts'))} |"
                )
        if reflection_analysis.get("charts"):
            lines.extend([
                "",
                "自动重绘图表:",
                "",
                "| 图表 | 说明 |",
                "|------|------|",
            ])
            for chart in reflection_analysis["charts"]:
                lines.append(f"| {chart['path']} | {chart['description']} |")
        if reflection_analysis.get("skipped"):
            lines.extend([
                "",
                "未生成项:",
                "",
                "| 名称 | 原因 |",
                "|------|------|",
            ])
            for item in reflection_analysis["skipped"]:
                lines.append(f"| {item.get('name', '')} | {item.get('reason', '')} |")

    return "\n".join(lines) + "\n"


def build_resolver(config_path: Path, path_config_path: Path, skip_backfill_evaluation: bool) -> HistoricalLogErrorResolver | None:
    if skip_backfill_evaluation:
        return None
    if not config_path.exists() or not path_config_path.exists():
        logger.warning("配置文件缺失，跳过旧日志 evaluation 补算")
        return None
    try:
        return HistoricalLogErrorResolver(str(config_path), str(path_config_path))
    except Exception as exc:  # pragma: no cover - defensive path for real data only
        logger.warning("初始化历史日志兼容解析器失败，跳过补算: %s", exc)
        return None


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s - %(message)s")

    reports_dir = resolve_workspace_path(args.reports_dir)
    experiments_dir = resolve_workspace_path(args.experiments_dir)
    output_dir = resolve_workspace_path(args.output_dir)
    config_path = resolve_workspace_path(args.config)
    path_config_path = resolve_workspace_path(args.paths)
    auto_analysis_output_root = resolve_workspace_path(args.auto_analysis_output_root)

    resolver = build_resolver(config_path, path_config_path, args.skip_backfill_evaluation)

    discovery = discover_candidate_logs(reports_dir, experiments_dir)
    candidate_logs = discovery.pop("candidate_logs")
    latest_records, scan_summary = collect_latest_records(candidate_logs, resolver)
    combo_summaries = build_combo_summaries(latest_records)
    strategy_summaries = summarize_groups(combo_summaries, "strategy")
    model_summaries = summarize_groups(combo_summaries, "model")
    dataset_summaries = summarize_groups(combo_summaries, "dataset")
    sample_stats_by_dataset = build_sample_stats(latest_records)
    chart_manifest = generate_all_charts(
        output_dir,
        combo_summaries,
        strategy_summaries,
        model_summaries,
        sample_stats_by_dataset,
        args.top_samples,
    )

    reflection_analysis: dict[str, Any] | None = None
    if not args.skip_reflection_analysis_charts:
        analysis_search_root: Path | None = reports_dir
        preferred_analysis_dir: Path | None = None
        if args.analysis_source_dir:
            analysis_input = resolve_workspace_path(args.analysis_source_dir)
            if (analysis_input / "wrong_runs_backfill.jsonl").exists():
                preferred_analysis_dir = analysis_input
                analysis_search_root = analysis_input.parent
            else:
                analysis_search_root = analysis_input
                preferred_analysis_dir = discover_latest_analysis_dir(analysis_input)
        else:
            preferred_analysis_dir = discover_latest_analysis_dir(reports_dir)

        reflection_analysis = generate_reflection_analysis_artifacts(
            latest_records=latest_records,
            output_dir=output_dir / "reflection_analysis",
            analysis_search_root=analysis_search_root,
            preferred_analysis_dir=preferred_analysis_dir,
            auto_complete_missing_analysis=args.auto_complete_reflection_analysis,
            config_path=config_path,
            path_config_path=path_config_path,
            auto_output_root=auto_analysis_output_root,
            auto_analysis_model=args.auto_analysis_model,
            auto_reflection_model_override=args.auto_reflection_model_override,
            auto_max_workers=args.auto_analysis_max_workers,
        )
        if reflection_analysis.get("charts"):
            chart_manifest.extend(reflection_analysis["charts"])

    generated_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    summary_payload = {
        "generated_at": generated_at,
        "rules": {
            "dedupe_key": "dataset::strategy::model::sample_id",
            "selection": "prefer newer timestamp, then richer record quality",
            "backfill_evaluation": not args.skip_backfill_evaluation,
            "auto_complete_reflection_analysis": args.auto_complete_reflection_analysis,
        },
        "sources": discovery,
        "scan_summary": scan_summary,
        "dataset_summaries": dataset_summaries,
        "strategy_summaries": strategy_summaries,
        "model_summaries": model_summaries,
        "combo_summaries": combo_summaries,
        "sample_stats_by_dataset": sample_stats_by_dataset,
        "charts": chart_manifest,
        "reflection_analysis": reflection_analysis,
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "historical_test_report.json", summary_payload)
    write_json(output_dir / "source_inventory.json", {**discovery, **scan_summary})
    write_jsonl(output_dir / "latest_sample_records.jsonl", [strip_internal_fields(row) for row in latest_records])

    markdown_report = generate_markdown_report(
        generated_at=generated_at,
        discovery=discovery,
        scan_summary=scan_summary,
        combo_summaries=combo_summaries,
        strategy_summaries=strategy_summaries,
        model_summaries=model_summaries,
        sample_stats_by_dataset=sample_stats_by_dataset,
        chart_manifest=chart_manifest,
        reflection_analysis=reflection_analysis,
    )
    (output_dir / "historical_test_report.md").write_text(markdown_report, encoding="utf-8")

    print(
        json.dumps(
            {
                "output_dir": project_rel(output_dir),
                "historical_test_report": project_rel(output_dir / "historical_test_report.json"),
                "historical_markdown_report": project_rel(output_dir / "historical_test_report.md"),
                "latest_sample_records": project_rel(output_dir / "latest_sample_records.jsonl"),
                "chart_count": len(chart_manifest),
                "latest_unique_records": scan_summary.get("latest_unique_records", 0),
                "combo_count": len(combo_summaries),
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
