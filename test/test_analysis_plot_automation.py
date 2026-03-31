from __future__ import annotations

import json
from pathlib import Path

import src.scripts.analysis_plot_automation as analysis_plot_automation
from src.scripts.analysis_plot_automation import (
    build_synthetic_report_manifest,
    discover_latest_analysis_dir,
    generate_reflection_analysis_artifacts,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", encoding="utf-8")


def _make_latest_record(
    *,
    dataset: str,
    strategy: str,
    model: str,
    sample_id: str,
    difficulty: str,
    status: str,
    has_prediction: bool,
    execution_match: bool | None,
    raw_row: dict,
) -> dict:
    return {
        "dataset": dataset,
        "strategy": strategy,
        "model": model,
        "sample_id": sample_id,
        "db_id": raw_row.get("db_id"),
        "question": raw_row.get("question"),
        "difficulty": difficulty,
        "status": status,
        "has_prediction": has_prediction,
        "execution_match": execution_match,
        "exact_match": False if execution_match is False else execution_match,
        "source_log": f"log/experiments/{dataset}_{strategy}_{model}.jsonl",
        "source_line": 1,
        "_raw_record": raw_row,
    }


def test_discover_latest_analysis_dir_prefers_newer_generated_at(tmp_path: Path):
    older_dir = tmp_path / "analysis_old"
    newer_dir = tmp_path / "analysis_new"
    for directory, generated_at in [
        (older_dir, "2026-03-30T01:00:00"),
        (newer_dir, "2026-03-31T01:00:00"),
    ]:
        directory.mkdir(parents=True)
        (directory / "wrong_runs_backfill.jsonl").write_text("", encoding="utf-8")
        (directory / "analysis_report.json").write_text(
            json.dumps({"generated_at": generated_at}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    discovered = discover_latest_analysis_dir(tmp_path)

    assert discovered == newer_dir


def test_build_synthetic_report_manifest_from_backfill(tmp_path: Path):
    analysis_dir = tmp_path / "analysis"
    log_path = tmp_path / "spider_baseline_direct_gpt-4o-mini_20260331.jsonl"
    manifest_path = tmp_path / "manifest.json"

    log_rows = [
        {
            "dataset": "spider",
            "strategy": "baseline_direct",
            "model": "gpt-4o-mini",
            "sample_id": "spider_dev_24",
            "db_id": "concert_singer",
            "question": "q1",
            "difficulty": "extra",
            "output": {
                "status": "success",
                "predicted_sql": "SELECT 1",
                "evaluation": {"execution_match": False, "exact_match": False},
            },
        },
        {
            "dataset": "spider",
            "strategy": "baseline_direct",
            "model": "gpt-4o-mini",
            "sample_id": "spider_dev_25",
            "db_id": "concert_singer",
            "question": "q2",
            "difficulty": "extra",
            "output": {
                "status": "success",
                "predicted_sql": "SELECT 2",
                "evaluation": {"execution_match": True, "exact_match": False},
            },
        },
    ]
    _write_jsonl(log_path, log_rows)

    analysis_dir.mkdir(parents=True)
    _write_jsonl(
        analysis_dir / "wrong_runs_backfill.jsonl",
        [
            {
                "dataset": "spider",
                "strategy": "baseline_direct",
                "model": "gpt-4o-mini",
                "sample_id": "spider_dev_24",
                "source_log_path": str(log_path.resolve()),
            }
        ],
    )

    manifest = build_synthetic_report_manifest(analysis_dir, manifest_path, resolver=None)

    assert len(manifest) == 1
    row = manifest[0]
    assert row["dataset"] == "spider"
    assert row["strategy"] == "baseline_direct"
    assert row["model"] == "gpt-4o-mini"
    assert row["total"] == 2
    assert row["completed"] == 2
    assert row["by_difficulty"]["extra"]["count"] == 2
    assert manifest_path.exists()


def test_generate_reflection_analysis_artifacts_supports_multiple_datasets(tmp_path: Path):
    analysis_dir = tmp_path / "analysis"
    output_dir = tmp_path / "output"
    analysis_dir.mkdir(parents=True)

    spider_raw = {
        "dataset": "spider",
        "strategy": "baseline_direct",
        "model": "gpt-4o-mini",
        "sample_id": "spider_dev_24",
        "db_id": "concert_singer",
        "question": "q1",
        "output": {
            "status": "success",
            "predicted_sql": "SELECT 1",
            "evaluation": {"execution_match": False, "exact_match": False},
            "reflection": {"explanation": "The join path is wrong."},
        },
    }
    bird_raw = {
        "dataset": "bird",
        "strategy": "workflow",
        "model": "deepseek-chat",
        "sample_id": "bird_dev_1",
        "db_id": "financial",
        "question": "q2",
        "output": {
            "status": "error",
            "error_message": "sqlite3.OperationalError: no such column: wrong_alias",
            "evaluation": {},
        },
    }

    _write_jsonl(
        analysis_dir / "wrong_runs_backfill.jsonl",
        [
            {
                "dataset": "spider",
                "strategy": "baseline_direct",
                "model": "gpt-4o-mini",
                "sample_id": "spider_dev_24",
                "question": "q1",
                "db_id": "concert_singer",
                "source_log_path": str((tmp_path / "spider_baseline_direct_gpt-4o-mini_20260331.jsonl").resolve()),
            }
        ],
    )
    _write_jsonl(
        analysis_dir / "sample_analysis_canonical.jsonl",
        [
            {
                "dataset": "spider",
                "strategy": "baseline_direct",
                "model": "gpt-4o-mini",
                "sample_id": "spider_dev_24",
                "difficulty": "extra",
                "analysis_status": "ok",
                "canonical_primary_failure_modes": ["wrong_join_path"],
                "canonical_weighted_failure_modes": [{"label": "wrong_join_path", "weight": 1.0}],
                "mechanism_top_levels": [{"label": "reasoning_failure", "weight": 1.0}],
            }
        ],
    )

    latest_records = [
        _make_latest_record(
            dataset="spider",
            strategy="baseline_direct",
            model="gpt-4o-mini",
            sample_id="spider_dev_24",
            difficulty="extra",
            status="success",
            has_prediction=True,
            execution_match=False,
            raw_row=spider_raw,
        ),
        _make_latest_record(
            dataset="bird",
            strategy="workflow",
            model="deepseek-chat",
            sample_id="bird_dev_1",
            difficulty="medium",
            status="error",
            has_prediction=False,
            execution_match=None,
            raw_row=bird_raw,
        ),
    ]

    summary = generate_reflection_analysis_artifacts(
        latest_records=latest_records,
        output_dir=output_dir,
        analysis_search_root=tmp_path,
        preferred_analysis_dir=analysis_dir,
    )

    assert summary["status"] == "generated"
    assert summary["manifest_entries"] == 2
    assert set(summary["datasets"]) == {"bird", "spider"}
    assert summary["family_source_counts"]["canonical"] == 1
    assert (output_dir / "analysis_manifest.json").exists()
    assert (output_dir / "error_analysis_records.jsonl").exists()
    assert (output_dir / "family_source_coverage.png").exists()
    assert (output_dir / "mechanism_source_coverage.png").exists()
    assert (output_dir / "sample_error_rate_ranked_spider.png").exists()
    assert (output_dir / "sample_error_rate_ranked_bird.png").exists()
    assert (output_dir / "sample_error_rate_ranked_by_mechanism_spider.png").exists()
    assert (output_dir / "sample_error_rate_ranked_by_mechanism_bird.png").exists()
    assert (output_dir / "error_distribution_stacked_weighted_all.png").exists()
    assert (output_dir / "error_distribution_stacked_weighted_bird.png").exists()
    assert (output_dir / "mechanism_distribution_stacked_all.png").exists()


def test_generate_reflection_analysis_artifacts_auto_completes_missing_annotations(
    tmp_path: Path,
    monkeypatch,
):
    output_dir = tmp_path / "output"
    config_path = tmp_path / "config.yaml"
    path_config_path = tmp_path / "path.yaml"
    config_path.write_text("model: {}\n", encoding="utf-8")
    path_config_path.write_text("{}\n", encoding="utf-8")

    raw_row = {
        "dataset": "bird",
        "strategy": "workflow",
        "model": "deepseek-chat",
        "sample_id": "bird_dev_1",
        "db_id": "financial",
        "question": "q1",
        "output": {
            "status": "error",
            "error_message": "sqlite3.OperationalError: no such column: wrong_alias",
            "evaluation": {},
        },
    }
    latest_records = [
        _make_latest_record(
            dataset="bird",
            strategy="workflow",
            model="deepseek-chat",
            sample_id="bird_dev_1",
            difficulty="medium",
            status="error",
            has_prediction=False,
            execution_match=None,
            raw_row=raw_row,
        )
    ]

    def fake_auto_complete_missing_analysis(**_kwargs):
        generated_dir = tmp_path / "auto_analysis"
        generated_dir.mkdir(parents=True, exist_ok=True)
        _write_jsonl(
            generated_dir / "wrong_runs_backfill.jsonl",
            [
                {
                    "dataset": "bird",
                    "strategy": "workflow",
                    "model": "deepseek-chat",
                    "sample_id": "bird_dev_1",
                    "source_log_path": str((tmp_path / "bird_workflow_deepseek-chat.jsonl").resolve()),
                    "reflection": {
                        "explanation": "The SQL referenced a non-existent alias.",
                    },
                }
            ],
        )
        _write_jsonl(
            generated_dir / "sample_analysis_canonical.jsonl",
            [
                {
                    "dataset": "bird",
                    "strategy": "workflow",
                    "model": "deepseek-chat",
                    "sample_id": "bird_dev_1",
                    "canonical_primary_failure_modes": ["wrong column reference"],
                    "canonical_weighted_failure_modes": [
                        {"label": "wrong column reference", "weight": 1.0}
                    ],
                    "mechanism_top_levels": [
                        {"label": "sql_construction_or_execution", "weight": 1.0}
                    ],
                }
            ],
        )
        return (
            {
                "status": "generated",
                "generated_dir": generated_dir.as_posix(),
                "missing_failed_records_before": 1,
            },
            generated_dir,
        )

    monkeypatch.setattr(
        analysis_plot_automation,
        "_auto_complete_missing_analysis",
        fake_auto_complete_missing_analysis,
    )

    summary = generate_reflection_analysis_artifacts(
        latest_records=latest_records,
        output_dir=output_dir,
        analysis_search_root=tmp_path,
        auto_complete_missing_analysis=True,
        config_path=config_path,
        path_config_path=path_config_path,
    )

    assert summary["status"] == "generated"
    assert summary["auto_completion"]["status"] == "generated"
    assert summary["family_source_counts"]["canonical"] == 1
    assert summary["mechanism_source_counts"]["canonical"] == 1
    assert any(item["dir"] == (tmp_path / "auto_analysis").as_posix() for item in summary["annotation_dirs"])
