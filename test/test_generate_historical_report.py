from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from src.scripts.generate_historical_report import (
    build_combo_summaries,
    build_sample_stats,
    collect_latest_records,
    generate_all_charts,
    normalize_experiment_record,
)


def _make_log_row(
    *,
    dataset: str = "spider",
    strategy: str = "baseline_direct",
    model: str = "gpt-4o-mini",
    sample_id: str = "spider_dev_001",
    question: str = "How many users?",
    db_id: str = "test_db",
    status: str = "success",
    predicted_sql: str | None = "SELECT COUNT(*) FROM users",
    execution_match: bool | None = True,
    exact_match: bool | None = True,
    difficulty: str | None = "easy",
    timestamp: str = "2026-03-30T10:00:00",
) -> dict:
    output: dict[str, object] = {
        "status": status,
        "metrics": {
            "total_input_tokens": 10,
            "total_output_tokens": 5,
            "total_thinking_tokens": 2,
            "execution_time_ms": 1234,
        },
    }
    if predicted_sql is not None:
        output["predicted_sql"] = predicted_sql
    if execution_match is not None or exact_match is not None:
        output["evaluation"] = {
            "execution_match": execution_match,
            "exact_match": exact_match,
        }

    return {
        "dataset": dataset,
        "strategy": strategy,
        "model": model,
        "sample_id": sample_id,
        "db_id": db_id,
        "question": question,
        "difficulty": difficulty,
        "timestamp": timestamp,
        "output": output,
    }


def test_collect_latest_records_prefers_newer_timestamp(tmp_path: Path):
    older_path = tmp_path / "spider_baseline_direct_gpt-4o-mini_20260329.jsonl"
    newer_path = tmp_path / "spider_baseline_direct_gpt-4o-mini_20260330.jsonl"

    older_row = _make_log_row(
        sample_id="spider_dev_001",
        execution_match=False,
        exact_match=False,
        timestamp="2026-03-29T10:00:00",
    )
    newer_row = _make_log_row(
        sample_id="spider_dev_001",
        execution_match=True,
        exact_match=False,
        timestamp="2026-03-30T10:00:00",
    )

    older_path.write_text(json.dumps(older_row, ensure_ascii=False) + "\n", encoding="utf-8")
    newer_path.write_text(json.dumps(newer_row, ensure_ascii=False) + "\n", encoding="utf-8")

    latest_records, summary = collect_latest_records([older_path, newer_path], resolver=None)

    assert summary["latest_unique_records"] == 1
    assert len(latest_records) == 1
    assert latest_records[0]["execution_match"] is True
    assert latest_records[0]["source_log"].endswith("spider_baseline_direct_gpt-4o-mini_20260330.jsonl")


def test_normalize_experiment_record_uses_resolver_for_missing_fields(tmp_path: Path):
    class FakeResolver:
        def get_or_compute_evaluation(self, row, dataset_hint=None):
            return {"execution_match": True, "exact_match": False}

        def get_sample(self, dataset, sample_id):
            return SimpleNamespace(difficulty="hard")

    row = _make_log_row(difficulty=None, execution_match=None, exact_match=None)
    row["output"].pop("evaluation", None)

    normalized = normalize_experiment_record(
        row,
        log_path=tmp_path / "spider_baseline_direct_gpt-4o-mini_20260330.jsonl",
        line_no=1,
        file_mtime=0,
        resolver=FakeResolver(),
    )

    assert normalized is not None
    assert normalized["execution_match"] is True
    assert normalized["exact_match"] is False
    assert normalized["difficulty"] == "hard"


def test_build_combo_summaries_and_sample_stats():
    latest_records = [
        {
            "dataset": "spider",
            "strategy": "baseline_direct",
            "model": "gpt-4o-mini",
            "sample_id": "spider_dev_001",
            "task_id": None,
            "db_id": "db1",
            "question": "q1",
            "difficulty": "easy",
            "status": "success",
            "has_prediction": True,
            "execution_match": True,
            "exact_match": False,
            "main_input_tokens": 10,
            "main_output_tokens": 5,
            "main_thinking_tokens": 0,
            "reflection_input_tokens": 0,
            "reflection_output_tokens": 0,
            "reflection_thinking_tokens": 0,
            "total_input_tokens": 10,
            "total_output_tokens": 5,
            "total_thinking_tokens": 0,
            "execution_time_ms": 100.0,
            "timestamp": "2026-03-30T10:00:00",
            "observed_at": "2026-03-30T10:00:00+00:00",
            "source_log": "log/experiments/a.jsonl",
            "source_line": 1,
        },
        {
            "dataset": "spider",
            "strategy": "baseline_direct",
            "model": "gpt-4o-mini",
            "sample_id": "spider_dev_002",
            "task_id": None,
            "db_id": "db1",
            "question": "q2",
            "difficulty": "hard",
            "status": "failed",
            "has_prediction": False,
            "execution_match": None,
            "exact_match": None,
            "main_input_tokens": 0,
            "main_output_tokens": 0,
            "main_thinking_tokens": 0,
            "reflection_input_tokens": 0,
            "reflection_output_tokens": 0,
            "reflection_thinking_tokens": 0,
            "total_input_tokens": 0,
            "total_output_tokens": 0,
            "total_thinking_tokens": 0,
            "execution_time_ms": None,
            "timestamp": "2026-03-30T10:00:00",
            "observed_at": "2026-03-30T10:00:00+00:00",
            "source_log": "log/experiments/a.jsonl",
            "source_line": 2,
        },
        {
            "dataset": "spider",
            "strategy": "workflow",
            "model": "gpt-4o-mini",
            "sample_id": "spider_dev_001",
            "task_id": None,
            "db_id": "db1",
            "question": "q1",
            "difficulty": "easy",
            "status": "success",
            "has_prediction": True,
            "execution_match": False,
            "exact_match": False,
            "main_input_tokens": 12,
            "main_output_tokens": 6,
            "main_thinking_tokens": 0,
            "reflection_input_tokens": 0,
            "reflection_output_tokens": 0,
            "reflection_thinking_tokens": 0,
            "total_input_tokens": 12,
            "total_output_tokens": 6,
            "total_thinking_tokens": 0,
            "execution_time_ms": 200.0,
            "timestamp": "2026-03-30T10:00:00",
            "observed_at": "2026-03-30T10:00:00+00:00",
            "source_log": "log/experiments/b.jsonl",
            "source_line": 1,
        },
    ]

    combo_summaries = build_combo_summaries(latest_records)
    combo_lookup = {(row["strategy"], row["model"]): row for row in combo_summaries}

    baseline_summary = combo_lookup[("baseline_direct", "gpt-4o-mini")]
    assert baseline_summary["total_samples"] == 2
    assert baseline_summary["evaluated_samples"] == 1
    assert baseline_summary["execution_accuracy"] == 1.0
    assert baseline_summary["resolved_accuracy"] == 0.5
    assert baseline_summary["coverage_rate"] == 0.5
    assert baseline_summary["by_difficulty"]["easy"]["execution_accuracy"] == 1.0
    assert baseline_summary["by_difficulty"]["hard"]["resolved_accuracy"] == 0.0

    sample_stats = build_sample_stats(latest_records)
    spider_samples = {row["sample_id"]: row for row in sample_stats["spider"]}
    assert spider_samples["spider_dev_001"]["attempts"] == 2
    assert spider_samples["spider_dev_001"]["failures"] == 1
    assert spider_samples["spider_dev_001"]["failure_rate"] == 0.5
    assert spider_samples["spider_dev_002"]["attempts"] == 1
    assert spider_samples["spider_dev_002"]["failure_rate"] == 1.0


def test_generate_all_charts_smoke(tmp_path: Path):
    combo_summaries = [
        {
            "dataset": "spider",
            "strategy": "baseline_direct",
            "model": "gpt-4o-mini",
            "total_samples": 10,
            "evaluated_samples": 10,
            "success_samples": 8,
            "predicted_samples": 10,
            "execution_accuracy": 0.8,
            "resolved_accuracy": 0.8,
            "coverage_rate": 1.0,
            "avg_total_tokens": 120.0,
            "avg_execution_time_ms": 500.0,
            "total_input_tokens": 1000,
            "total_output_tokens": 200,
        },
        {
            "dataset": "spider",
            "strategy": "workflow",
            "model": "gemini-2.0-flash-lite",
            "total_samples": 10,
            "evaluated_samples": 10,
            "success_samples": 7,
            "predicted_samples": 10,
            "execution_accuracy": 0.7,
            "resolved_accuracy": 0.7,
            "coverage_rate": 1.0,
            "avg_total_tokens": 220.0,
            "avg_execution_time_ms": 900.0,
            "total_input_tokens": 2000,
            "total_output_tokens": 300,
        },
    ]
    strategy_summaries = [
        {
            "strategy": "baseline_direct",
            "total_samples": 10,
            "execution_accuracy": 0.8,
            "resolved_accuracy": 0.8,
            "coverage_rate": 1.0,
            "avg_total_tokens": 120.0,
        },
        {
            "strategy": "workflow",
            "total_samples": 10,
            "execution_accuracy": 0.7,
            "resolved_accuracy": 0.7,
            "coverage_rate": 1.0,
            "avg_total_tokens": 220.0,
        },
    ]
    model_summaries = [
        {
            "model": "gpt-4o-mini",
            "total_samples": 10,
            "execution_accuracy": 0.8,
            "resolved_accuracy": 0.8,
            "coverage_rate": 1.0,
            "avg_total_tokens": 120.0,
        },
        {
            "model": "gemini-2.0-flash-lite",
            "total_samples": 10,
            "execution_accuracy": 0.7,
            "resolved_accuracy": 0.7,
            "coverage_rate": 1.0,
            "avg_total_tokens": 220.0,
        },
    ]
    sample_stats_by_dataset = {
        "spider": [
            {
                "dataset": "spider",
                "sample_id": "spider_dev_001",
                "difficulty": "easy",
                "db_id": "db1",
                "attempts": 2,
                "failures": 1,
                "failure_rate": 0.5,
            },
            {
                "dataset": "spider",
                "sample_id": "spider_dev_002",
                "difficulty": "hard",
                "db_id": "db2",
                "attempts": 2,
                "failures": 2,
                "failure_rate": 1.0,
            },
        ]
    }

    manifest = generate_all_charts(
        tmp_path,
        combo_summaries,
        strategy_summaries,
        model_summaries,
        sample_stats_by_dataset,
        top_samples=10,
    )

    assert manifest
    assert (tmp_path / "charts" / "overall_strategy_ranking.png").exists()
    assert (tmp_path / "charts" / "accuracy_heatmap_spider.png").exists()
    assert (tmp_path / "charts" / "hardest_samples_spider.png").exists()
