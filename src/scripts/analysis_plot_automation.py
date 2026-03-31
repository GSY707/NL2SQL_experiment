from __future__ import annotations

import json
import logging
import shutil
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.scripts.analyze_reflections_with_llm import (
    DEFAULT_ANALYSIS_MODEL,
    run_reflection_analysis_rows,
)
from src.scripts.backfill_reflection_from_reports import (
    BackfillTarget,
    is_reflection_enabled,
    run_reflection_backfill_targets,
)
from src.scripts.historical_log_error_support import (
    HistoricalLogErrorResolver,
    iter_latest_log_records,
    load_yaml_file,
)
from src.scripts.plot_error_distribution_stacked import (
    ERROR_FAMILY_COLORS,
    ERROR_FAMILY_ORDER,
    build_distribution,
    plot_chart,
)
from src.scripts.plot_mechanism_distribution_stacked import (
    MECHANISM_COLORS,
    MECHANISM_LABELS,
    MECHANISM_ORDER,
    normalize_mechanism_label,
)
from src.scripts.plot_sample_error_rates_fresh_common import (
    DATASET_LABELS,
    MODEL_RANK,
    collect_record_error_texts,
    dataset_sort_key,
    filter_zero_error_rows,
    infer_error_family_from_record,
    map_error_to_family,
    plot_ranked_error_rates,
    plot_ranked_error_rates_by_strategy_model_sections,
)


logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DIFFICULTY_RANK = {
    "extra": 0,
    "hard": 1,
    "medium": 2,
    "easy": 3,
    "unknown": 4,
}
SOURCE_ORDER = ["canonical", "log_heuristic", "fallback"]
SOURCE_LABELS = {
    "canonical": "已有 Canonical 标注",
    "log_heuristic": "日志启发式归因",
    "fallback": "回退规则归因",
}
SOURCE_COLORS = {
    "canonical": "#175cd3",
    "log_heuristic": "#039855",
    "fallback": "#98a2b3",
}
AUTO_ANALYSIS_DIR_PREFIX = "auto_reflection_analysis_"


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + ("\n" if rows else ""),
        encoding="utf-8",
    )


def _reset_output_dir(path: Path) -> None:
    if path.exists():
        for child in path.iterdir():
            if child.is_dir():
                shutil.rmtree(child)
            else:
                child.unlink()
    path.mkdir(parents=True, exist_ok=True)


def _project_rel(path: Path | str | None) -> str | None:
    if path is None:
        return None
    target = Path(path)
    try:
        return target.resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return target.as_posix()


def _parse_generated_at(path: Path) -> tuple[float, str]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return path.stat().st_mtime, path.name

    generated_at = str(payload.get("generated_at") or "").strip()
    if not generated_at:
        return path.stat().st_mtime, path.name

    try:
        timestamp = datetime.fromisoformat(generated_at).timestamp()
    except ValueError:
        timestamp = path.stat().st_mtime
    return timestamp, generated_at


def discover_latest_analysis_dir(search_root: Path) -> Path | None:
    candidates = discover_analysis_dirs(search_root)
    return candidates[0] if candidates else None


def discover_analysis_dirs(search_root: Path | None, preferred_analysis_dir: Path | None = None) -> list[Path]:
    candidates: list[tuple[float, str, Path]] = []
    seen: set[Path] = set()

    if search_root is not None and search_root.exists():
        for backfill_path in search_root.rglob("wrong_runs_backfill.jsonl"):
            analysis_dir = backfill_path.parent.resolve()
            if analysis_dir in seen:
                continue
            marker = analysis_dir / "analysis_report.json"
            if marker.exists():
                score, label = _parse_generated_at(marker)
            else:
                score, label = backfill_path.stat().st_mtime, analysis_dir.name
            candidates.append((score, label, analysis_dir))
            seen.add(analysis_dir)

    candidates.sort(key=lambda item: (item[0], item[1], item[2].as_posix()), reverse=True)
    ordered = [path for _score, _label, path in candidates]

    if preferred_analysis_dir is not None:
        preferred = preferred_analysis_dir.resolve()
        if preferred in ordered:
            ordered.remove(preferred)
        ordered.insert(0, preferred)

    return ordered


def _row_has_prediction(row: dict[str, Any]) -> bool:
    output = row.get("output") or {}
    predicted_sql = output.get("predicted_sql") or output.get("final_answer_sql") or row.get("predicted_sql")
    if predicted_sql is None:
        return False
    if isinstance(predicted_sql, str):
        return bool(predicted_sql.strip())
    return True


def _row_completed(row: dict[str, Any]) -> bool:
    output = row.get("output") or {}
    status = output.get("status", row.get("status"))
    return status == "success" and _row_has_prediction(row)


def _resolve_difficulty(
    row: dict[str, Any],
    resolver: HistoricalLogErrorResolver | None,
    dataset: str,
    sample_id: str,
) -> str:
    difficulty = str(row.get("difficulty") or "").strip()
    if difficulty:
        return difficulty
    if resolver is None:
        return "unknown"
    sample = resolver.get_sample(dataset, sample_id)
    if sample is None:
        return "unknown"
    return str(sample.difficulty or "unknown")


def build_synthetic_report_manifest(
    analysis_dir: Path,
    output_path: Path,
    resolver: HistoricalLogErrorResolver | None = None,
) -> list[dict[str, Any]]:
    backfill_path = analysis_dir / "wrong_runs_backfill.jsonl"
    if not backfill_path.exists():
        raise FileNotFoundError(f"Missing wrong_runs_backfill.jsonl in {analysis_dir}")

    grouped_rows: dict[Path, list[dict[str, Any]]] = {}
    for line in backfill_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        source_log_path = str(row.get("source_log_path") or "").strip()
        if not source_log_path:
            continue
        source_log = Path(source_log_path).resolve()
        grouped_rows.setdefault(source_log, []).append(row)

    manifest: list[dict[str, Any]] = []
    for log_path, backfill_rows in sorted(grouped_rows.items(), key=lambda item: item[0].as_posix()):
        if not log_path.exists():
            logger.warning("分析目录引用的 source_log_path 不存在: %s", log_path)
            continue

        latest_rows = iter_latest_log_records(log_path)
        if not latest_rows:
            continue

        first_row = latest_rows[0]
        dataset = str(first_row.get("dataset") or backfill_rows[0].get("dataset") or "").strip()
        model = str(first_row.get("model") or backfill_rows[0].get("model") or "").strip()
        strategy = str(first_row.get("strategy") or backfill_rows[0].get("strategy") or "").strip()

        total = len(latest_rows)
        completed = 0
        failed = 0
        by_difficulty: dict[str, dict[str, int]] = {}

        for row in latest_rows:
            sample_id = str(row.get("sample_id") or "").strip()
            difficulty = _resolve_difficulty(row, resolver, dataset, sample_id)
            bucket = by_difficulty.setdefault(difficulty, {"count": 0, "evaluated": 0})
            bucket["count"] += 1
            if _row_completed(row):
                bucket["evaluated"] += 1
                completed += 1
            else:
                failed += 1

        manifest.append(
            {
                "dataset": dataset,
                "model": model,
                "strategy": strategy,
                "status": "completed" if failed == 0 else "partial",
                "total": total,
                "completed": completed,
                "failed": failed,
                "log_path": str(log_path.resolve()),
                "by_difficulty": by_difficulty,
            }
        )

    _write_json(output_path, manifest)
    return manifest


def _record_chart(chart_manifest: list[dict[str, str]], path: Path, description: str) -> None:
    chart_manifest.append(
        {
            "name": path.stem,
            "path": _project_rel(path) or path.as_posix(),
            "description": description,
        }
    )


def _analysis_identity(dataset: Any, strategy: Any, model: Any, sample_id: Any) -> str:
    return "::".join(
        [
            str(dataset or "").strip(),
            str(strategy or "").strip(),
            str(model or "").strip(),
            str(sample_id or "").strip(),
        ]
    )


def _analysis_identity_from_row(row: dict[str, Any]) -> str:
    return _analysis_identity(
        row.get("dataset"),
        row.get("strategy"),
        row.get("model"),
        row.get("sample_id"),
    )


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def _extract_reflection_explanation(row: dict[str, Any]) -> str:
    output = row.get("output") if isinstance(row.get("output"), dict) else {}
    reflection = output.get("reflection") or row.get("reflection")
    if not isinstance(reflection, dict):
        return ""
    return str(reflection.get("explanation") or "").strip()


def _absolute_source_log_path(record: dict[str, Any]) -> str | None:
    source_log = str(record.get("source_log") or "").strip()
    if not source_log:
        raw_record = record.get("_raw_record")
        if isinstance(raw_record, dict):
            source_log = str(raw_record.get("source_log") or raw_record.get("log_path") or "").strip()
    if not source_log:
        return None
    source_path = Path(source_log)
    if not source_path.is_absolute():
        source_path = PROJECT_ROOT / source_path
    return str(source_path.resolve())


def _build_backfill_lookup(analysis_dirs: list[Path]) -> dict[str, dict[str, Any]]:
    lookup: dict[str, dict[str, Any]] = {}
    for analysis_dir in analysis_dirs:
        for row in _read_jsonl(analysis_dir / "wrong_runs_backfill.jsonl"):
            identity = _analysis_identity_from_row(row)
            if not identity or identity == "::::" or identity in lookup:
                continue
            lookup[identity] = row
    return lookup


def _build_analysis_input_row_from_record(
    record: dict[str, Any],
    resolver: HistoricalLogErrorResolver,
) -> dict[str, Any]:
    raw_record = _as_raw_record(record)
    dataset = str(record.get("dataset") or raw_record.get("dataset") or "").strip()
    strategy = str(record.get("strategy") or raw_record.get("strategy") or "").strip()
    model = str(record.get("model") or raw_record.get("model") or "").strip()
    sample_id = str(record.get("sample_id") or raw_record.get("sample_id") or "").strip()
    sample = resolver.get_sample(dataset, sample_id)

    output = raw_record.get("output") if isinstance(raw_record.get("output"), dict) else {}
    evaluation = resolver.get_or_compute_evaluation(raw_record, dataset)
    reflection = output.get("reflection") or raw_record.get("reflection")

    return {
        "dataset": dataset,
        "strategy": strategy,
        "model": model,
        "sample_id": sample_id,
        "db_id": record.get("db_id") or raw_record.get("db_id") or (sample.db_id if sample is not None else None),
        "question": record.get("question") or raw_record.get("question") or (sample.question if sample is not None else None),
        "gold_sql": raw_record.get("gold_sql") or (sample.gold_sql if sample is not None else None),
        "predicted_sql": output.get("predicted_sql") or output.get("final_answer_sql") or raw_record.get("predicted_sql"),
        "source_report": raw_record.get("source_report"),
        "source_log_path": _absolute_source_log_path(record),
        "status": output.get("status", raw_record.get("status") or record.get("status")),
        "error_message": output.get("error_message") or raw_record.get("error_message") or evaluation.get("error"),
        "evaluation": evaluation,
        "reflection": reflection,
        "reflection_log": [],
        "had_reflection": bool(_extract_reflection_explanation(raw_record)),
        "timestamp": raw_record.get("timestamp") or datetime.now().isoformat(),
    }


def _build_backfill_target_from_record(record: dict[str, Any]) -> BackfillTarget | None:
    if record.get("status") != "success":
        return None
    if not record.get("has_prediction"):
        return None
    if record.get("execution_match") is not False:
        return None

    raw_record = _as_raw_record(record)
    output = raw_record.get("output") if isinstance(raw_record.get("output"), dict) else {}
    predicted_sql = output.get("predicted_sql") or output.get("final_answer_sql") or raw_record.get("predicted_sql")
    if not predicted_sql:
        return None

    evaluation = output.get("evaluation") or raw_record.get("evaluation") or {}
    if not isinstance(evaluation, dict):
        evaluation = {}

    return BackfillTarget(
        source_report=str(raw_record.get("source_report") or ""),
        log_path=_absolute_source_log_path(record) or "",
        dataset=str(record.get("dataset") or raw_record.get("dataset") or ""),
        strategy=str(record.get("strategy") or raw_record.get("strategy") or ""),
        model=str(record.get("model") or raw_record.get("model") or ""),
        sample_id=str(record.get("sample_id") or raw_record.get("sample_id") or ""),
        predicted_sql=str(predicted_sql),
        evaluation_error=str(evaluation.get("error") or "").strip() or None,
        question=record.get("question") or raw_record.get("question"),
        db_id=record.get("db_id") or raw_record.get("db_id"),
        had_reflection=bool(_extract_reflection_explanation(raw_record)),
    )


def _auto_complete_missing_analysis(
    *,
    latest_records: list[dict[str, Any]],
    annotation_lookup: dict[str, dict[str, Any]],
    backfill_lookup: dict[str, dict[str, Any]],
    config_path: Path,
    path_config_path: Path,
    auto_output_root: Path | None,
    analysis_model: str,
    reflection_model_override: str | None,
    max_workers: int | None,
) -> tuple[dict[str, Any], Path | None]:
    missing_records = [
        record
        for record in latest_records
        if _record_outcome(record) == "failed"
        and _analysis_identity_from_row(record) not in annotation_lookup
    ]
    if not missing_records:
        return {
            "status": "not_needed",
            "missing_failed_records_before": 0,
        }, None

    if not config_path.exists() or not path_config_path.exists():
        return {
            "status": "skipped",
            "reason": "missing_config_or_path_config",
            "missing_failed_records_before": len(missing_records),
        }, None

    config = load_yaml_file(str(config_path))
    path_config = load_yaml_file(str(path_config_path))
    resolver = HistoricalLogErrorResolver(str(config_path), str(path_config_path))

    reused_backfill_rows = 0
    reused_log_reflections = 0
    direct_without_reflection = 0
    backfill_targets: list[BackfillTarget] = []
    direct_rows_by_identity: dict[str, dict[str, Any]] = {}

    for record in missing_records:
        identity = _analysis_identity_from_row(record)
        existing_backfill_row = backfill_lookup.get(identity)
        if existing_backfill_row and _extract_reflection_explanation(existing_backfill_row):
            direct_rows_by_identity[identity] = existing_backfill_row
            reused_backfill_rows += 1
            continue

        if _extract_reflection_explanation(_as_raw_record(record)):
            direct_rows_by_identity[identity] = _build_analysis_input_row_from_record(record, resolver)
            reused_log_reflections += 1
            continue

        target = None
        if is_reflection_enabled(str(record.get("strategy") or ""), config):
            target = _build_backfill_target_from_record(record)
        if target is not None:
            backfill_targets.append(target)
            continue

        direct_rows_by_identity[identity] = existing_backfill_row or _build_analysis_input_row_from_record(record, resolver)
        direct_without_reflection += 1

    output_root = auto_output_root or (PROJECT_ROOT / "log" / "reports")
    generated_dir = output_root / f"{AUTO_ANALYSIS_DIR_PREFIX}{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    generated_dir.mkdir(parents=True, exist_ok=True)

    generated_rows: list[dict[str, Any]] = []
    backfill_result: dict[str, Any] | None = None
    try:
        if backfill_targets:
            generated_backfill_path = generated_dir / ".generated_backfill_only.jsonl"
            backfill_result = run_reflection_backfill_targets(
                targets=backfill_targets,
                config=config,
                path_config=path_config,
                output_path=generated_backfill_path,
                resume=False,
                max_workers=max_workers,
                reflection_model_override=reflection_model_override,
            )
            generated_rows = list(backfill_result.get("rows") or [])

        combined_rows_by_identity = dict(direct_rows_by_identity)
        for row in generated_rows:
            combined_rows_by_identity[_analysis_identity_from_row(row)] = row

        combined_rows = [
            combined_rows_by_identity[identity]
            for identity in sorted(combined_rows_by_identity.keys())
        ]
        _write_jsonl(generated_dir / "wrong_runs_backfill.jsonl", combined_rows)

        analysis_result = run_reflection_analysis_rows(
            rows=combined_rows,
            config=config,
            path_config=path_config,
            output_dir=generated_dir,
            analysis_model=analysis_model,
            max_workers=max_workers,
            resume=False,
            skip_llm_summary=True,
        )
    except Exception as exc:
        logger.exception("自动补跑反思/归因失败")
        return {
            "status": "failed",
            "reason": str(exc),
            "missing_failed_records_before": len(missing_records),
            "generated_dir": _project_rel(generated_dir),
            "backfill_target_count": len(backfill_targets),
        }, None

    return {
        "status": "generated",
        "missing_failed_records_before": len(missing_records),
        "generated_dir": _project_rel(generated_dir),
        "analysis_input_rows": len(combined_rows),
        "backfill_target_count": len(backfill_targets),
        "reused_backfill_rows": reused_backfill_rows,
        "reused_log_reflections": reused_log_reflections,
        "direct_without_reflection": direct_without_reflection,
        "backfill": {
            key: value
            for key, value in (backfill_result or {}).items()
            if key != "rows"
        },
        "analysis": analysis_result,
    }, generated_dir


def _normalize_weight_map(weights: dict[str, float]) -> dict[str, float]:
    positive = {label: float(weight) for label, weight in weights.items() if float(weight) > 0}
    total = sum(positive.values())
    if total <= 0:
        return {}
    return {label: weight / total for label, weight in positive.items()}


def _weight_map_to_items(weights: dict[str, float]) -> list[dict[str, float | str]]:
    return [
        {"label": label, "weight": round(weight, 6)}
        for label, weight in sorted(weights.items(), key=lambda item: (-item[1], item[0]))
    ]


def _weight_items_to_map(items: list[dict[str, Any]] | None) -> dict[str, float]:
    weights: dict[str, float] = {}
    for item in items or []:
        if not isinstance(item, dict):
            continue
        label = str(item.get("label") or "").strip()
        if not label:
            continue
        try:
            weight = float(item.get("weight", 0.0))
        except (TypeError, ValueError):
            weight = 0.0
        if weight > 0:
            weights[label] = weights.get(label, 0.0) + weight
    return _normalize_weight_map(weights)


def _record_outcome(record: dict[str, Any]) -> str:
    if record.get("execution_match") is True:
        return "success"
    if record.get("status") != "success":
        return "failed"
    if not record.get("has_prediction"):
        return "failed"
    if record.get("execution_match") is False:
        return "failed"
    return "unknown"


def _as_raw_record(record: dict[str, Any]) -> dict[str, Any]:
    raw = record.get("_raw_record")
    if isinstance(raw, dict):
        return raw
    evaluation = {}
    if record.get("execution_match") is not None or record.get("exact_match") is not None:
        evaluation = {
            "execution_match": record.get("execution_match"),
            "exact_match": record.get("exact_match"),
        }
    return {
        "dataset": record.get("dataset"),
        "strategy": record.get("strategy"),
        "model": record.get("model"),
        "sample_id": record.get("sample_id"),
        "db_id": record.get("db_id"),
        "question": record.get("question"),
        "output": {
            "status": record.get("status"),
            "evaluation": evaluation,
        },
    }


def _extract_annotation_family_weights(row: dict[str, Any]) -> dict[str, float]:
    weights: dict[str, float] = defaultdict(float)

    weighted_values = row.get("canonical_weighted_failure_modes") or row.get("weighted_failure_modes") or []
    if isinstance(weighted_values, list):
        for item in weighted_values:
            if not isinstance(item, dict):
                continue
            label = map_error_to_family(str(item.get("label") or "").strip())
            try:
                weight = float(item.get("weight", 0.0))
            except (TypeError, ValueError):
                weight = 0.0
            if label and weight > 0:
                weights[label] += weight

    if not weights:
        for field_name in [
            "canonical_primary_failure_modes",
            "primary_failure_modes",
            "canonical_secondary_failure_modes",
            "secondary_failure_modes",
        ]:
            for raw_label in row.get(field_name) or []:
                label = map_error_to_family(str(raw_label or "").strip())
                if label:
                    weights[label] += 1.0
            if weights:
                break

    if not weights:
        fallback_label = infer_error_family_from_record(row)
        if fallback_label:
            weights[fallback_label] += 1.0

    return _normalize_weight_map(dict(weights))


def _extract_annotation_mechanism_weights(row: dict[str, Any]) -> dict[str, float]:
    weights: dict[str, float] = defaultdict(float)
    for item in row.get("mechanism_top_levels") or []:
        if not isinstance(item, dict):
            continue
        label = normalize_mechanism_label(str(item.get("label") or "").strip())
        try:
            weight = float(item.get("weight", 0.0))
        except (TypeError, ValueError):
            weight = 0.0
        if weight > 0:
            weights[label] += weight
    return _normalize_weight_map(dict(weights))


def _infer_family_weights(raw_record: dict[str, Any], record: dict[str, Any]) -> tuple[dict[str, float], str]:
    inferred = infer_error_family_from_record(raw_record)
    if inferred:
        return {inferred: 1.0}, "log_heuristic"

    if record.get("status") != "success" or not record.get("has_prediction"):
        return {"结构": 1.0}, "fallback"
    if record.get("execution_match") is False:
        return {"逻辑": 1.0}, "fallback"
    return {"其他": 1.0}, "fallback"


def _infer_mechanism_weights(
    raw_record: dict[str, Any],
    record: dict[str, Any],
    family_weights: dict[str, float],
) -> tuple[dict[str, float], str]:
    text_blob = "\n".join(collect_record_error_texts(raw_record)).lower()
    has_text_evidence = bool(text_blob.strip())
    primary_family = max(family_weights.items(), key=lambda item: item[1])[0] if family_weights else "其他"

    evaluation_tokens = [
        "equivalent",
        "annotation",
        "gold sql",
        "gold query",
        "evaluation mismatch",
        "matches the gold",
        "actually correct",
    ]
    information_tokens = [
        "insufficient information",
        "missing information",
        "information gap",
        "not enough information",
        "need schema",
        "didn't inspect",
        "did not inspect",
        "failed to inspect",
        "without checking",
        "unknown value",
        "missing schema",
        "lack of information",
        "信息不足",
        "未检查",
        "未查询",
    ]
    runtime_tokens = [
        "timeout",
        "timed out",
        "syntax",
        "sqlite",
        "parse error",
        "json",
        "traceback",
        "operationalerror",
        "programmingerror",
        "no such table",
        "no such column",
        "ambiguous column",
        "tool call",
        "rate limit",
        "no sql generated",
        "failed to generate sql",
    ]

    if primary_family == "评估/数据" or any(token in text_blob for token in evaluation_tokens):
        return {"evaluation_or_annotation_issue": 1.0}, "log_heuristic" if has_text_evidence else "fallback"

    if record.get("status") != "success" or not record.get("has_prediction") or primary_family == "结构":
        return {"sql_construction_or_execution": 1.0}, "log_heuristic" if has_text_evidence else "fallback"

    if any(token in text_blob for token in runtime_tokens):
        return {"sql_construction_or_execution": 1.0}, "log_heuristic"

    if any(token in text_blob for token in information_tokens):
        return {"insufficient_information": 1.0}, "log_heuristic"

    if record.get("execution_match") is False:
        return {"reasoning_failure": 1.0}, "log_heuristic" if has_text_evidence else "fallback"

    return {"other_or_unclear": 1.0}, "fallback"


def _build_annotation_lookup(analysis_dirs: list[Path]) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    lookup: dict[str, dict[str, Any]] = {}
    directory_summaries: list[dict[str, Any]] = []

    for analysis_dir in analysis_dirs:
        canonical_path = analysis_dir / "sample_analysis_canonical.jsonl"
        backfill_path = analysis_dir / "wrong_runs_backfill.jsonl"
        canonical_rows = _read_jsonl(canonical_path)
        backfill_rows = _read_jsonl(backfill_path)

        dataset_counts = Counter(str(row.get("dataset") or "").strip() or "unknown" for row in backfill_rows)
        accepted = 0
        for row in canonical_rows:
            identity = _analysis_identity_from_row(row)
            if not identity or identity == "::::":
                continue
            if identity in lookup:
                continue
            family_weights = _extract_annotation_family_weights(row)
            mechanism_weights = _extract_annotation_mechanism_weights(row)
            if not family_weights and not mechanism_weights:
                continue
            lookup[identity] = {
                "family_weights": family_weights,
                "mechanism_weights": mechanism_weights,
                "analysis_dir": _project_rel(analysis_dir),
            }
            accepted += 1

        directory_summaries.append(
            {
                "dir": _project_rel(analysis_dir),
                "canonical_path": _project_rel(canonical_path) if canonical_path.exists() else None,
                "backfill_path": _project_rel(backfill_path) if backfill_path.exists() else None,
                "canonical_rows": len(canonical_rows),
                "accepted_annotations": accepted,
                "backfill_rows": len(backfill_rows),
                "datasets": dict(sorted(dataset_counts.items(), key=lambda item: dataset_sort_key(item[0]))),
            }
        )

    return lookup, directory_summaries


def _build_analysis_manifest(latest_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for record in latest_records:
        grouped[(str(record.get("dataset") or ""), str(record.get("strategy") or ""), str(record.get("model") or ""))].append(record)

    manifest: list[dict[str, Any]] = []
    for (dataset, strategy, model), records in sorted(grouped.items(), key=lambda item: (dataset_sort_key(item[0][0]), item[0][1], item[0][2])):
        by_difficulty: dict[str, dict[str, int]] = {}
        known = 0
        failed = 0
        for record in records:
            difficulty = str(record.get("difficulty") or "unknown")
            bucket = by_difficulty.setdefault(difficulty, {"total": 0, "known": 0, "failed": 0})
            bucket["total"] += 1
            outcome = _record_outcome(record)
            if outcome != "unknown":
                known += 1
                bucket["known"] += 1
            if outcome == "failed":
                failed += 1
                bucket["failed"] += 1

        manifest.append(
            {
                "dataset": dataset,
                "strategy": strategy,
                "model": model,
                "total": len(records),
                "known": known,
                "failed": failed,
                "by_difficulty": by_difficulty,
            }
        )

    return manifest


def _build_error_analysis_records(
    latest_records: list[dict[str, Any]],
    annotation_lookup: dict[str, dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    error_records: list[dict[str, Any]] = []
    family_source_counts: Counter[str] = Counter()
    mechanism_source_counts: Counter[str] = Counter()
    by_dataset: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "failed_records": 0,
            "family_source_counts": Counter(),
            "mechanism_source_counts": Counter(),
            "strategies": set(),
            "models": set(),
        }
    )

    for record in latest_records:
        if _record_outcome(record) != "failed":
            continue

        raw_record = _as_raw_record(record)
        identity = _analysis_identity_from_row(record)
        annotation = annotation_lookup.get(identity) or {}

        family_weights = annotation.get("family_weights") or {}
        if family_weights:
            family_source = "canonical"
        else:
            family_weights, family_source = _infer_family_weights(raw_record, record)

        mechanism_weights = annotation.get("mechanism_weights") or {}
        if mechanism_weights:
            mechanism_source = "canonical"
        else:
            mechanism_weights, mechanism_source = _infer_mechanism_weights(raw_record, record, family_weights)

        family_source_counts[family_source] += 1
        mechanism_source_counts[mechanism_source] += 1

        dataset = str(record.get("dataset") or "unknown")
        dataset_bucket = by_dataset[dataset]
        dataset_bucket["failed_records"] += 1
        dataset_bucket["family_source_counts"][family_source] += 1
        dataset_bucket["mechanism_source_counts"][mechanism_source] += 1
        dataset_bucket["strategies"].add(str(record.get("strategy") or ""))
        dataset_bucket["models"].add(str(record.get("model") or ""))

        error_records.append(
            {
                "dataset": dataset,
                "strategy": str(record.get("strategy") or ""),
                "model": str(record.get("model") or ""),
                "sample_id": str(record.get("sample_id") or ""),
                "db_id": record.get("db_id"),
                "difficulty": str(record.get("difficulty") or "unknown"),
                "status": record.get("status"),
                "source_log": record.get("source_log"),
                "source_line": record.get("source_line"),
                "family_source": family_source,
                "mechanism_source": mechanism_source,
                "primary_error_family": max(family_weights.items(), key=lambda item: item[1])[0],
                "primary_mechanism": max(mechanism_weights.items(), key=lambda item: item[1])[0],
                "error_family_weights": _weight_map_to_items(family_weights),
                "mechanism_top_levels": _weight_map_to_items(mechanism_weights),
                "has_reflection": bool(((raw_record.get("output") or {}).get("reflection") or raw_record.get("reflection"))),
                "has_error_message": bool(str(((raw_record.get("output") or {}).get("error_message") or raw_record.get("error_message") or "")).strip()),
                "annotation_dir": annotation.get("analysis_dir"),
            }
        )

    error_records.sort(
        key=lambda row: (
            dataset_sort_key(str(row.get("dataset") or "unknown")),
            str(row.get("strategy") or ""),
            str(row.get("model") or ""),
            str(row.get("sample_id") or ""),
        )
    )

    coverage_rows: list[dict[str, Any]] = []
    for dataset, payload in sorted(by_dataset.items(), key=lambda item: dataset_sort_key(item[0])):
        coverage_rows.append(
            {
                "dataset": dataset,
                "failed_records": payload["failed_records"],
                "family_source_counts": dict(payload["family_source_counts"]),
                "mechanism_source_counts": dict(payload["mechanism_source_counts"]),
                "strategy_count": len(payload["strategies"]),
                "model_count": len(payload["models"]),
            }
        )

    return error_records, {
        "family_source_counts": dict(family_source_counts),
        "mechanism_source_counts": dict(mechanism_source_counts),
        "by_dataset": coverage_rows,
    }


def _build_ranked_rows_from_error_records(
    latest_records: list[dict[str, Any]],
    error_records: list[dict[str, Any]],
    *,
    stack_by: str,
    dataset_filter: str | None,
) -> list[dict[str, Any]]:
    error_lookup = {
        _analysis_identity_from_row(row): row
        for row in error_records
    }
    attempts_by_sample: Counter[tuple[str, str]] = Counter()
    errors_by_sample: Counter[tuple[str, str]] = Counter()
    stack_errors_by_sample: dict[tuple[str, str], Counter[str]] = defaultdict(Counter)
    sample_meta: dict[tuple[str, str], dict[str, Any]] = {}

    for record in latest_records:
        dataset = str(record.get("dataset") or "")
        if dataset_filter is not None and dataset != dataset_filter:
            continue

        outcome = _record_outcome(record)
        if outcome == "unknown":
            continue

        sample_id = str(record.get("sample_id") or "")
        sample_key = (dataset, sample_id)
        attempts_by_sample[sample_key] += 1
        sample_meta[sample_key] = {
            "dataset": dataset,
            "sample_id": sample_id,
            "difficulty": str(record.get("difficulty") or "unknown"),
        }

        if outcome != "failed":
            continue

        errors_by_sample[sample_key] += 1
        if stack_by == "strategy":
            weights = {str(record.get("strategy") or ""): 1.0}
        elif stack_by == "model":
            weights = {str(record.get("model") or ""): 1.0}
        else:
            analysis_row = error_lookup.get(_analysis_identity_from_row(record)) or {}
            if stack_by == "error_family":
                weights = _weight_items_to_map(analysis_row.get("error_family_weights")) or {"其他": 1.0}
            elif stack_by == "mechanism":
                weights = _weight_items_to_map(analysis_row.get("mechanism_top_levels")) or {"other_or_unclear": 1.0}
            else:
                raise ValueError(f"Unsupported stack_by: {stack_by}")

        for key, weight in weights.items():
            if weight > 0:
                stack_errors_by_sample[sample_key][key] += weight

    rows: list[dict[str, Any]] = []
    for sample_key, attempts in attempts_by_sample.items():
        meta = sample_meta[sample_key]
        errors = errors_by_sample.get(sample_key, 0)
        difficulty = meta["difficulty"]
        rows.append(
            {
                "sample_id": meta["sample_id"],
                "dataset": meta["dataset"],
                "difficulty": difficulty,
                "difficulty_rank": DIFFICULTY_RANK.get(difficulty, DIFFICULTY_RANK["unknown"]),
                "attempts": attempts,
                "errors": errors,
                "error_rate": errors / attempts if attempts else 0.0,
                "stack_error_rates": {
                    key: count / attempts
                    for key, count in stack_errors_by_sample[sample_key].items()
                    if count > 0
                },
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


def _build_ranked_rows_by_model_section_from_error_records(
    latest_records: list[dict[str, Any]],
    *,
    dataset_filter: str,
) -> list[dict[str, Any]]:
    attempts_by_sample: Counter[str] = Counter()
    errors_by_sample: Counter[str] = Counter()
    stack_errors_by_sample: dict[str, Counter[str]] = defaultdict(Counter)
    model_presence: dict[str, set[str]] = defaultdict(set)
    difficulty_by_sample: dict[str, str] = {}

    for record in latest_records:
        dataset = str(record.get("dataset") or "")
        if dataset != dataset_filter:
            continue

        outcome = _record_outcome(record)
        if outcome == "unknown":
            continue

        sample_id = str(record.get("sample_id") or "")
        model = str(record.get("model") or "")
        strategy = str(record.get("strategy") or "")
        if not sample_id or not model or not strategy:
            continue

        attempts_by_sample[sample_id] += 1
        model_presence[sample_id].add(model)
        difficulty_by_sample[sample_id] = str(record.get("difficulty") or "unknown")

        if outcome == "failed":
            errors_by_sample[sample_id] += 1
            stack_errors_by_sample[sample_id][f"{model}::{strategy}"] += 1

    rows: list[dict[str, Any]] = []
    for sample_id, attempts in attempts_by_sample.items():
        difficulty = difficulty_by_sample.get(sample_id, "unknown")
        errors = errors_by_sample.get(sample_id, 0)
        rows.append(
            {
                "sample_id": sample_id,
                "dataset": dataset_filter,
                "models": sorted(model_presence.get(sample_id, set()), key=lambda value: MODEL_RANK.get(value, len(MODEL_RANK))),
                "difficulty": difficulty,
                "difficulty_rank": DIFFICULTY_RANK.get(difficulty, DIFFICULTY_RANK["unknown"]),
                "attempts": attempts,
                "errors": errors,
                "error_rate": errors / attempts if attempts else 0.0,
                "stack_error_rates": {
                    key: count / attempts
                    for key, count in stack_errors_by_sample[sample_id].items()
                    if count > 0
                },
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


def _build_denominator_by_group(latest_records: list[dict[str, Any]], dataset_filter: str | None) -> dict[tuple[str, str], int]:
    counts: Counter[tuple[str, str]] = Counter()
    for record in latest_records:
        dataset = str(record.get("dataset") or "")
        if dataset_filter is not None and dataset != dataset_filter:
            continue
        if _record_outcome(record) == "unknown":
            continue
        model = str(record.get("model") or "").strip()
        strategy = str(record.get("strategy") or "").strip()
        if model and strategy:
            counts[(model, strategy)] += 1
    return dict(counts)


def _dataset_display_name(dataset: str) -> str:
    return DATASET_LABELS.get(dataset, dataset)


def _plot_source_coverage(
    *,
    error_records: list[dict[str, Any]],
    source_field: str,
    title: str,
    output_path: Path,
) -> bool:
    if not error_records:
        return False

    counts_by_dataset: dict[str, Counter[str]] = defaultdict(Counter)
    overall = Counter()
    for row in error_records:
        dataset = str(row.get("dataset") or "unknown")
        source = str(row.get(source_field) or "fallback")
        counts_by_dataset[dataset][source] += 1
        overall[source] += 1

    datasets = sorted(counts_by_dataset.keys(), key=dataset_sort_key)
    labels = [_dataset_display_name(dataset) for dataset in datasets] + ["Overall"]
    counters = [counts_by_dataset[dataset] for dataset in datasets] + [overall]

    positions = np.arange(len(labels))
    bottoms = np.zeros(len(labels))
    totals = [sum(counter.values()) for counter in counters]

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 1.6), 6.2))
    for source in SOURCE_ORDER:
        heights = [counter.get(source, 0) / total * 100.0 if total else 0.0 for counter, total in zip(counters, totals)]
        ax.bar(
            positions,
            heights,
            bottom=bottoms,
            width=0.7,
            color=SOURCE_COLORS[source],
            edgecolor="white",
            linewidth=0.4,
            label=SOURCE_LABELS[source],
        )
        bottoms += np.asarray(heights)

    for idx, total in enumerate(totals):
        ax.text(positions[idx], min(102.0, bottoms[idx] + 1.2), f"n={total}", ha="center", va="bottom", fontsize=9, color="#344054")

    ax.set_title(title)
    ax.set_ylabel("占失败记录比例 (%)")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 108)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)
    return True


def generate_reflection_analysis_artifacts(
    *,
    latest_records: list[dict[str, Any]],
    output_dir: Path,
    analysis_search_root: Path | None = None,
    preferred_analysis_dir: Path | None = None,
    auto_complete_missing_analysis: bool = False,
    config_path: Path | None = None,
    path_config_path: Path | None = None,
    auto_output_root: Path | None = None,
    auto_analysis_model: str = DEFAULT_ANALYSIS_MODEL,
    auto_reflection_model_override: str | None = None,
    auto_max_workers: int | None = None,
) -> dict[str, Any]:
    _reset_output_dir(output_dir)

    manifest_rows = _build_analysis_manifest(latest_records)
    manifest_path = output_dir / "analysis_manifest.json"
    _write_json(manifest_path, manifest_rows)

    analysis_dirs = discover_analysis_dirs(analysis_search_root, preferred_analysis_dir=preferred_analysis_dir)
    backfill_lookup = _build_backfill_lookup(analysis_dirs)
    annotation_lookup, annotation_dirs = _build_annotation_lookup(analysis_dirs)

    auto_completion: dict[str, Any] | None = None
    generated_analysis_dir: Path | None = None
    if auto_complete_missing_analysis:
        if config_path is None or path_config_path is None:
            auto_completion = {
                "status": "skipped",
                "reason": "missing_config_paths",
            }
        else:
            auto_completion, generated_analysis_dir = _auto_complete_missing_analysis(
                latest_records=latest_records,
                annotation_lookup=annotation_lookup,
                backfill_lookup=backfill_lookup,
                config_path=config_path,
                path_config_path=path_config_path,
                auto_output_root=auto_output_root,
                analysis_model=auto_analysis_model,
                reflection_model_override=auto_reflection_model_override,
                max_workers=auto_max_workers,
            )
            if generated_analysis_dir is not None:
                analysis_dirs = [generated_analysis_dir] + [
                    path for path in analysis_dirs
                    if path.resolve() != generated_analysis_dir.resolve()
                ]
                backfill_lookup = _build_backfill_lookup(analysis_dirs)
                annotation_lookup, annotation_dirs = _build_annotation_lookup(analysis_dirs)

    error_records, coverage_summary = _build_error_analysis_records(latest_records, annotation_lookup)

    error_records_path = output_dir / "error_analysis_records.jsonl"
    _write_jsonl(error_records_path, error_records)

    if not error_records:
        summary = {
            "status": "skipped",
            "reason": "no_failed_records",
            "source_dir": _project_rel(preferred_analysis_dir or analysis_search_root),
            "analysis_dirs": [_project_rel(path) for path in analysis_dirs],
            "annotation_dirs": annotation_dirs,
            "manifest_path": _project_rel(manifest_path),
            "error_records_path": _project_rel(error_records_path),
            "datasets": [],
            "auto_completion": auto_completion,
            "charts": [],
            "json_outputs": [path for path in [_project_rel(manifest_path), _project_rel(error_records_path)] if path],
            "skipped": [],
        }
        _write_json(output_dir / "reflection_analysis_summary.json", summary)
        return summary

    chart_manifest: list[dict[str, str]] = []
    json_outputs: list[str] = [path for path in [_project_rel(manifest_path), _project_rel(error_records_path)] if path]
    skipped: list[dict[str, str]] = []

    family_source_path = output_dir / "family_source_coverage.png"
    if _plot_source_coverage(
        error_records=error_records,
        source_field="family_source",
        title="错误大类归因来源覆盖率",
        output_path=family_source_path,
    ):
        _record_chart(chart_manifest, family_source_path, "各数据集错误大类归因来源覆盖率")

    mechanism_source_path = output_dir / "mechanism_source_coverage.png"
    if _plot_source_coverage(
        error_records=error_records,
        source_field="mechanism_source",
        title="高层机制归因来源覆盖率",
        output_path=mechanism_source_path,
    ):
        _record_chart(chart_manifest, mechanism_source_path, "各数据集高层机制归因来源覆盖率")

    datasets = sorted({str(row.get("dataset") or "unknown") for row in error_records}, key=dataset_sort_key)
    dataset_descriptions = {
        "error_family": "按错误大类叠加的样本错误率排序图",
        "model": "按模型叠加的样本错误率排序图",
        "strategy": "按策略叠加的样本错误率排序图",
        "mechanism": "按高层机制叠加的样本错误率排序图",
    }

    for dataset in datasets:
        dataset_label = _dataset_display_name(dataset)
        for stack_by, base_name in [
            ("error_family", "sample_error_rate_ranked"),
            ("model", "sample_error_rate_ranked_by_model"),
            ("strategy", "sample_error_rate_ranked_by_strategy"),
            ("mechanism", "sample_error_rate_ranked_by_mechanism"),
        ]:
            rows = _build_ranked_rows_from_error_records(
                latest_records,
                error_records,
                stack_by=stack_by,
                dataset_filter=dataset,
            )
            rows, hidden_zero_error_count = filter_zero_error_rows(rows)
            if not rows:
                skipped.append({"name": f"{base_name}_{dataset}", "reason": "no_error_rows"})
                continue

            json_path = output_dir / f"{base_name}_{dataset}.json"
            png_path = output_dir / f"{base_name}_{dataset}.png"
            _write_json(json_path, rows)
            plot_ranked_error_rates(
                rows,
                png_path,
                stack_by=stack_by,
                hidden_zero_error_count=hidden_zero_error_count,
                section_by="difficulty",
            )
            json_outputs.append(_project_rel(json_path) or json_path.as_posix())
            _record_chart(chart_manifest, png_path, f"{dataset_label}: {dataset_descriptions[stack_by]}")

        strategy_model_rows = _build_ranked_rows_by_model_section_from_error_records(
            latest_records,
            dataset_filter=dataset,
        )
        strategy_model_rows, hidden_zero_error_count = filter_zero_error_rows(strategy_model_rows)
        if strategy_model_rows:
            json_path = output_dir / f"sample_error_rate_ranked_by_strategy_model_sections_{dataset}.json"
            png_path = output_dir / f"sample_error_rate_ranked_by_strategy_model_sections_{dataset}.png"
            _write_json(json_path, strategy_model_rows)
            plot_ranked_error_rates_by_strategy_model_sections(
                strategy_model_rows,
                png_path,
                hidden_zero_error_count=hidden_zero_error_count,
            )
            json_outputs.append(_project_rel(json_path) or json_path.as_posix())
            _record_chart(chart_manifest, png_path, f"{dataset_label}: 按模型分区、按策略叠加的样本错误率排序图")
        else:
            skipped.append({"name": f"sample_error_rate_ranked_by_strategy_model_sections_{dataset}", "reason": "no_error_rows"})

    for dataset_filter, suffix, dataset_label in [(None, "all", "全项目聚合")] + [
        (dataset, dataset, _dataset_display_name(dataset)) for dataset in datasets
    ]:
        scope_rows = [row for row in error_records if dataset_filter is None or row.get("dataset") == dataset_filter]
        denominator_by_group = _build_denominator_by_group(latest_records, dataset_filter=dataset_filter)

        models, strategies, error_types, percentage_by_group, error_count_by_group, total_error_rate_by_group = build_distribution(
            scope_rows,
            "error_family_weights",
            1,
            len(ERROR_FAMILY_ORDER),
            denominator_by_group,
            transform_label=None,
            ordered_labels=ERROR_FAMILY_ORDER,
            default_label="其他",
        )
        if models and strategies:
            error_distribution_path = output_dir / f"error_distribution_stacked_weighted_{suffix}.png"
            plot_chart(
                models,
                strategies,
                error_types,
                percentage_by_group,
                error_count_by_group,
                denominator_by_group,
                total_error_rate_by_group,
                error_distribution_path,
                "error_family_weights",
                chart_title=f"{dataset_label} 错误率构成（按错误大类）",
                subtitle="每个柱子代表一个模型-策略组合；柱内颜色表示各错误大类对总测试样本错误率的贡献；柱顶显示 错误数/总数 与总错误率",
                legend_title="错误大类",
                colors=ERROR_FAMILY_COLORS,
                label_display_map={name: name for name in ERROR_FAMILY_ORDER},
            )
            _record_chart(chart_manifest, error_distribution_path, f"{dataset_label}: 按错误大类聚合的堆叠错误分布图")
        else:
            skipped.append({"name": f"error_distribution_stacked_weighted_{suffix}", "reason": "no_distribution_groups"})

        models, strategies, mechanism_labels, percentage_by_group, error_count_by_group, total_error_rate_by_group = build_distribution(
            scope_rows,
            "mechanism_top_levels",
            1,
            len(MECHANISM_ORDER),
            denominator_by_group,
            transform_label=normalize_mechanism_label,
            ordered_labels=MECHANISM_ORDER,
            default_label="other_or_unclear",
        )
        if models and strategies:
            mechanism_distribution_path = output_dir / f"mechanism_distribution_stacked_{suffix}.png"
            plot_chart(
                models,
                strategies,
                mechanism_labels,
                percentage_by_group,
                error_count_by_group,
                denominator_by_group,
                total_error_rate_by_group,
                mechanism_distribution_path,
                "mechanism_top_levels",
                chart_title=f"{dataset_label} 错误率构成（按高层机制）",
                subtitle="每个柱子代表一个模型-策略组合；柱内颜色表示高层机制对总测试样本错误率的贡献；柱顶显示 错误数/总数 与总错误率",
                legend_title="高层机制",
                colors=MECHANISM_COLORS,
                label_display_map=MECHANISM_LABELS,
            )
            _record_chart(chart_manifest, mechanism_distribution_path, f"{dataset_label}: 按高层机制聚合的堆叠错误分布图")
        else:
            skipped.append({"name": f"mechanism_distribution_stacked_{suffix}", "reason": "no_distribution_groups"})

    summary = {
        "status": "generated",
        "source_dir": _project_rel(preferred_analysis_dir or analysis_search_root),
        "analysis_dirs": [_project_rel(path) for path in analysis_dirs],
        "annotation_dirs": annotation_dirs,
        "canonical_paths": [
            _project_rel(path / "sample_analysis_canonical.jsonl")
            for path in analysis_dirs
            if (path / "sample_analysis_canonical.jsonl").exists()
        ],
        "manifest_path": _project_rel(manifest_path),
        "error_records_path": _project_rel(error_records_path),
        "manifest_entries": len(manifest_rows),
        "datasets": datasets,
        "failed_record_count": len(error_records),
        "family_source_counts": coverage_summary["family_source_counts"],
        "mechanism_source_counts": coverage_summary["mechanism_source_counts"],
        "by_dataset": coverage_summary["by_dataset"],
        "auto_completion": auto_completion,
        "charts": chart_manifest,
        "json_outputs": json_outputs,
        "skipped": skipped,
    }
    _write_json(output_dir / "reflection_analysis_summary.json", summary)
    return summary