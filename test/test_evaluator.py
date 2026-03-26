"""
Unit tests for Evaluator module.
"""

import json
from pathlib import Path

import pytest
from src.data_loader.models import ColumnInfo, TableInfo, SchemaInfo, Sample
from src.evaluator.evaluator import Evaluator
from src.evaluator.models import EvalResult, EvaluationSummary


class TestEvaluatorModels:
    """Test evaluator model classes."""
    
    def test_eval_result_creation(self):
        """Test EvalResult creation."""
        result = EvalResult(
            sample_id="test_001",
            execution_match=True,
            exact_match=True
        )
        assert result.sample_id == "test_001"
        assert result.execution_match is True
        assert result.exact_match is True
        assert result.error is None
    
    def test_eval_result_with_error(self):
        """Test EvalResult with error."""
        result = EvalResult(
            sample_id="test_002",
            execution_match=False,
            error="Syntax error in SQL"
        )
        assert result.sample_id == "test_002"
        assert result.execution_match is False
        assert result.error == "Syntax error in SQL"
    
    def test_evaluation_summary_creation(self):
        """Test EvaluationSummary creation."""
        summary = EvaluationSummary(
            dataset="spider",
            strategy="baseline_direct",
            model="gpt-4o-mini",
            total_samples=100,
            evaluated_samples=95,
            execution_accuracy=0.85
        )
        assert summary.dataset == "spider"
        assert summary.strategy == "baseline_direct"
        assert summary.total_samples == 100
        assert summary.evaluated_samples == 95
        assert summary.execution_accuracy == 0.85
    
    def test_evaluation_summary_with_difficulty(self):
        """Test EvaluationSummary with difficulty breakdown."""
        summary = EvaluationSummary(
            dataset="spider",
            strategy="baseline_direct",
            model="gpt-4o-mini",
            total_samples=100,
            evaluated_samples=100,
            execution_accuracy=0.80,
            by_difficulty={
                "easy": {"count": 40, "accuracy": 0.95},
                "medium": {"count": 35, "accuracy": 0.80},
                "hard": {"count": 25, "accuracy": 0.60}
            }
        )
        assert len(summary.by_difficulty) == 3
        assert summary.by_difficulty["easy"]["accuracy"] == 0.95
        assert summary.by_difficulty["hard"]["accuracy"] == 0.60


class TestEvaluationLogic:
    """Test evaluation logic."""
    
    def test_accuracy_calculation(self):
        """Test accuracy calculation."""
        results = [
            EvalResult("1", True, True),
            EvalResult("2", True, False),
            EvalResult("3", False, False),
            EvalResult("4", True, True),
            EvalResult("5", True, True),
        ]
        
        execution_correct = sum(1 for r in results if r.execution_match)
        exact_correct = sum(1 for r in results if r.exact_match)
        total = len(results)
        
        execution_accuracy = execution_correct / total
        exact_accuracy = exact_correct / total
        
        assert execution_accuracy == 0.8  # 4/5
        assert exact_accuracy == 0.6  # 3/5
    
    def test_difficulty_grouping(self):
        """Test grouping results by difficulty."""
        results_with_difficulty = [
            ("easy", EvalResult("1", True, True)),
            ("easy", EvalResult("2", True, True)),
            ("medium", EvalResult("3", False, False)),
            ("hard", EvalResult("4", False, False)),
            ("hard", EvalResult("5", True, False)),
        ]
        
        by_difficulty = {}
        for difficulty, result in results_with_difficulty:
            if difficulty not in by_difficulty:
                by_difficulty[difficulty] = []
            by_difficulty[difficulty].append(result)
        
        assert len(by_difficulty["easy"]) == 2
        assert len(by_difficulty["medium"]) == 1
        assert len(by_difficulty["hard"]) == 2
        
        # Calculate accuracy for each difficulty
        for diff, results in by_difficulty.items():
            correct = sum(1 for r in results if r.execution_match)
            accuracy = correct / len(results)
            
            if diff == "easy":
                assert accuracy == 1.0
            elif diff == "medium":
                assert accuracy == 0.0
            elif diff == "hard":
                assert accuracy == 0.5


class TestEvaluatorFromLog:
    """Test evaluator behavior on log files."""

    def test_evaluate_from_log_uses_last_record_per_sample(self, tmp_path, monkeypatch):
        sample = Sample(
            dataset="spider",
            sample_id="dup_001",
            db_id="test_db",
            question="How many users are there?",
            gold_sql="SELECT COUNT(*) FROM users",
            schema=SchemaInfo(
                db_id="test_db",
                tables=[TableInfo("users", [ColumnInfo("id", "number", True)])],
                foreign_keys=[],
            ),
            db_path=":memory:",
            difficulty="extra",
        )

        log_path = tmp_path / "duplicate.jsonl"
        records = [
            {
                "dataset": "spider",
                "strategy": "baseline_direct",
                "model": "gemini-3-flash-preview",
                "sample_id": "dup_001",
                "output": {"predicted_sql": "SELECT id FROM users"},
            },
            {
                "dataset": "spider",
                "strategy": "baseline_direct",
                "model": "gemini-3-flash-preview",
                "sample_id": "dup_001",
                "output": {"predicted_sql": "SELECT COUNT(*) FROM users"},
            },
        ]
        log_path.write_text("\n".join(json.dumps(record) for record in records), encoding="utf-8")

        class FakeAdapter:
            @staticmethod
            def evaluate_single(**kwargs):
                return EvalResult(
                    sample_id=kwargs["sample_id"],
                    execution_match=kwargs["pred_sql"] == "SELECT COUNT(*) FROM users",
                    exact_match=kwargs["pred_sql"] == "SELECT COUNT(*) FROM users",
                )

        evaluator = Evaluator({"data": {"spider": {}}})
        monkeypatch.setattr(evaluator, "_get_adapter", lambda dataset: FakeAdapter())

        summary = evaluator.evaluate_from_log(str(log_path), [sample])

        assert summary.total_samples == 1
        assert summary.evaluated_samples == 1
        assert summary.execution_accuracy == 1.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
