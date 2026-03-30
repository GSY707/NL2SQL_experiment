from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from src.data_loader.factory import DataLoaderFactory
from src.data_loader.models import Sample
from src.evaluator.evaluator import Evaluator


def load_yaml_file(path: str) -> dict[str, Any]:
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


def iter_latest_log_records(log_path: Path) -> list[dict[str, Any]]:
    latest_by_sample: dict[str, dict[str, Any]] = {}
    with log_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            sample_id = str(row.get("sample_id") or "").strip()
            if not sample_id:
                continue
            latest_by_sample[sample_id] = row
    return list(latest_by_sample.values())


class HistoricalLogErrorResolver:
    def __init__(self, config_path: str, path_config_path: str):
        self.config = build_full_dataset_config(load_yaml_file(config_path))
        self.path_config = load_yaml_file(path_config_path)
        self.evaluator = Evaluator(self.path_config)
        self.sample_maps: dict[str, dict[str, Sample]] = {}

    def _load_dataset_samples(self, dataset: str) -> dict[str, Sample]:
        dataset_key = str(dataset or "").strip()
        if not dataset_key:
            return {}
        if dataset_key not in self.sample_maps:
            bundle = DataLoaderFactory.load_dataset(
                dataset_key,
                self.path_config,
                self.config,
                apply_sampling=False,
            )
            self.sample_maps[dataset_key] = {
                sample.sample_id: sample for sample in bundle.samples
            }
        return self.sample_maps[dataset_key]

    def get_sample(self, dataset: str, sample_id: str) -> Sample | None:
        sample_lookup = self._load_dataset_samples(dataset)
        return sample_lookup.get(str(sample_id or "").strip())

    def _get_predicted_sql(self, row: dict[str, Any]) -> str | None:
        output = row.get("output") or {}
        predicted_sql = (
            output.get("predicted_sql")
            or output.get("final_answer_sql")
            or row.get("predicted_sql")
        )
        if predicted_sql is None:
            return None
        if isinstance(predicted_sql, str):
            return predicted_sql
        return str(predicted_sql)

    def get_or_compute_evaluation(
        self,
        row: dict[str, Any],
        dataset_hint: str | None = None,
    ) -> dict[str, Any]:
        output = row.get("output") or {}
        evaluation = output.get("evaluation") or row.get("evaluation") or {}
        if not isinstance(evaluation, dict):
            evaluation = {}

        if evaluation.get("execution_match") is not None:
            return evaluation

        status = output.get("status", row.get("status"))
        predicted_sql = self._get_predicted_sql(row)
        if status != "success":
            return evaluation
        if predicted_sql is None:
            return evaluation
        if isinstance(predicted_sql, str) and not predicted_sql.strip():
            return evaluation

        dataset = str(dataset_hint or row.get("dataset") or "").strip()
        sample_id = str(row.get("sample_id") or "").strip()
        sample = self.get_sample(dataset, sample_id)
        if sample is None:
            return evaluation

        adapter = self.evaluator._get_adapter(dataset)
        eval_result = adapter.evaluate_single(
            pred_sql=predicted_sql,
            gold_sql=sample.gold_sql,
            db_id=sample.db_id,
            db_path=sample.db_path,
            sample_id=sample.sample_id,
        )
        refreshed = {
            "execution_match": eval_result.execution_match,
            "exact_match": eval_result.exact_match,
            "error": eval_result.error,
        }

        if isinstance(row.get("output"), dict):
            row["output"]["evaluation"] = refreshed
        else:
            row["output"] = {"evaluation": refreshed}
        return refreshed

    def record_has_error(
        self,
        row: dict[str, Any],
        dataset_hint: str | None = None,
    ) -> bool:
        output = row.get("output") or {}
        status = output.get("status", row.get("status"))
        predicted_sql = self._get_predicted_sql(row)

        if status != "success":
            return True
        if predicted_sql is None:
            return True
        if isinstance(predicted_sql, str) and not predicted_sql.strip():
            return True

        evaluation = self.get_or_compute_evaluation(row, dataset_hint)
        return evaluation.get("execution_match") is False