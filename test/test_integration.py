"""
Integration tests for the complete NL2SQL experiment framework.
"""

import pytest
import tempfile
import os
import json
import yaml
from pathlib import Path
from types import SimpleNamespace
from src.data_loader.models import ColumnInfo, TableInfo, SchemaInfo, Sample
from src.data_loader.schema_serializer import SchemaSerializer
from src.strategies.models import StrategyResult, StrategyMetrics
from src.strategies.sql_extractor import SQLExtractor
from src.strategies.prompt_builder import PromptBuilder
from src.evaluator.models import EvalResult, EvaluationSummary
from src.runner.log_writer import LogWriter


class TestEndToEndWorkflow:
    """Test end-to-end workflow of the system."""
    
    def setup_method(self):
        """Set up test data for integration tests."""
        # Create a test schema
        self.schema = SchemaInfo(
            db_id="test_db",
            tables=[
                TableInfo(
                    table_name="users",
                    columns=[
                        ColumnInfo("id", "number", True),
                        ColumnInfo("name", "text", False),
                        ColumnInfo("email", "text", False)
                    ]
                ),
                TableInfo(
                    table_name="orders",
                    columns=[
                        ColumnInfo("order_id", "number", True),
                        ColumnInfo("user_id", "number", False),
                        ColumnInfo("total", "number", False)
                    ]
                )
            ],
            foreign_keys=[("orders", "user_id", "users", "id")]
        )
        
        # Create test samples
        self.samples = [
            Sample(
                dataset="spider",
                sample_id="test_001",
                db_id="test_db",
                question="How many users are there?",
                gold_sql="SELECT COUNT(*) FROM users",
                schema=self.schema,
                db_path="/path/to/db",
                difficulty="easy"
            ),
            Sample(
                dataset="spider",
                sample_id="test_002",
                db_id="test_db",
                question="List all order totals",
                gold_sql="SELECT total FROM orders",
                schema=self.schema,
                db_path="/path/to/db",
                difficulty="medium"
            )
        ]
    
    def test_full_pipeline_mock(self):
        """Test full pipeline with mock LLM responses."""
        from src.data_loader.schema_serializer import SchemaSerializer
        
        # Step 1: Serialize schema
        serializer = SchemaSerializer(format="compact")
        schema_str = serializer.serialize(self.schema)
        assert "users" in schema_str
        assert "orders" in schema_str
        
        # Step 2: Build prompt
        system_prompt, user_prompt = PromptBuilder.build_direct_prompt(
            db_id=self.samples[0].db_id,
            schema=schema_str,
            question=self.samples[0].question
        )
        assert "How many users are there?" in user_prompt
        
        # Step 3: Simulate LLM response
        llm_response = """
        Based on the schema, here's the SQL query:
        
        ```sql
        SELECT COUNT(*) FROM users
        ```
        """
        
        # Step 4: Extract SQL
        extractor = SQLExtractor()
        predicted_sql = extractor.extract(llm_response)
        assert predicted_sql is not None
        assert "SELECT" in predicted_sql
        assert "COUNT" in predicted_sql
        
        # Step 5: Create result
        result = StrategyResult(
            sample_id=self.samples[0].sample_id,
            predicted_sql=predicted_sql,
            status="success",
            metrics=StrategyMetrics(
                total_input_tokens=150,
                total_output_tokens=30,
                api_calls=1,
                execution_time_ms=500
            )
        )
        assert result.status == "success"
        
        # Step 6: Evaluate (mock)
        eval_result = EvalResult(
            sample_id=result.sample_id,
            execution_match=True,
            exact_match=True
        )
        assert eval_result.execution_match is True
        assert eval_result.exact_match is True
    
    def test_log_writer_integration(self):
        """Test log writer with sample data."""
        with tempfile.TemporaryDirectory() as tmpdir:
            # Create log writer
            writer = LogWriter(tmpdir)
            
            # Get log path
            log_path = writer.get_log_path("spider", "baseline_direct", "gpt-4o-mini")
            
            # Write sample log entry
            log_entry = {
                "sample_id": "test_001",
                "dataset": "spider",
                "question": "How many users?",
                "predicted_sql": "SELECT COUNT(*) FROM users",
                "gold_sql": "SELECT COUNT(*) FROM users",
                "status": "success",
                "execution_match": True,
                "exact_match": True
            }
            
            writer.append(log_entry, log_path)
            
            # Verify file exists and contains data
            assert Path(log_path).exists()
            with open(log_path, 'r') as f:
                content = f.read()
                assert "test_001" in content
                assert "SELECT COUNT(*)" in content
    
    def test_multiple_formats_consistency(self):
        """Test that different schema formats are consistent."""
        from src.data_loader.schema_serializer import SchemaSerializer
        
        formats = ["compact", "create_table", "detailed"]
        
        for fmt in formats:
            serializer = SchemaSerializer(format=fmt)
            schema_str = serializer.serialize(self.schema)
            assert "users" in schema_str
            assert "orders" in schema_str
            
            # CREATE TABLE format should mention foreign keys
            if fmt == "create_table":
                assert "FOREIGN KEY" in schema_str or "REFERENCES" in schema_str

    def test_runner_log_includes_intermediate_outputs(self, monkeypatch, tmp_path):
        """Runner should persist intermediate outputs for fallback observability."""
        from src.runner.experiment_runner import ExperimentRunner
        from src.runner.config import ExperimentConfig

        config_path = tmp_path / "config.yaml"
        path_config_path = tmp_path / "path.yaml"

        config_path.write_text(
            yaml.safe_dump({"logging": {"root": str(tmp_path / "log")}}),
            encoding="utf-8",
        )
        path_config_path.write_text(
            yaml.safe_dump({"data": {"spider": {}}}),
            encoding="utf-8",
        )

        sample = self.samples[0]
        bundle = SimpleNamespace(samples=[sample])
        monkeypatch.setattr(
            "src.runner.experiment_runner.DataLoaderFactory.load_dataset",
            lambda *args, **kwargs: bundle,
        )

        class FakeStrategy:
            @staticmethod
            def execute(_sample, _llm_client, _config):
                return StrategyResult(
                    sample_id=sample.sample_id,
                    predicted_sql="SELECT 1",
                    status="success",
                    metrics=StrategyMetrics(api_calls=1),
                    intermediate_outputs={
                        "vanna_used": False,
                        "fallback": True,
                        "fallback_reason": "vanna_unavailable",
                    },
                )

        monkeypatch.setattr(
            "src.runner.experiment_runner.StrategyFactory.create_strategy",
            lambda *args, **kwargs: FakeStrategy(),
        )

        class FakeLLM:
            def __init__(self):
                self.conversation_log = ["sys: prompt", "user: question", "LLM: SELECT 1"]

            def reset_conversation_log(self):
                self.conversation_log = []

        monkeypatch.setattr(
            "src.runner.experiment_runner.ExperimentRunner._create_llm_client",
            lambda *_args, **_kwargs: FakeLLM(),
        )

        runner = ExperimentRunner(str(config_path), str(path_config_path))
        summary = runner.run(
            ExperimentConfig(
                dataset="spider",
                strategy="framework_vanna",
                model="deepseek-v3.2",
                resume=False,
                auto_evaluate=False,
            )
        )

        with open(summary["log_path"], "r", encoding="utf-8") as f:
            record = json.loads(f.readline())

        assert record["output"]["final_answer_sql"] == "SELECT 1"
        assert record["output"]["intermediate_outputs"]["vanna_used"] is False
        assert record["output"]["intermediate_outputs"]["fallback_reason"] == "vanna_unavailable"


class TestErrorHandling:
    """Test error handling across modules."""
    
    def test_sql_extraction_malformed_response(self):
        """Test SQL extraction with malformed LLM response."""
        extractor = SQLExtractor()
        malformed_responses = [
            "",
            "No SQL here",
            "SELECT * FROM",  # Incomplete SQL
            "```\n\n```",  # Empty code block
        ]
        
        for response in malformed_responses:
            sql = extractor.extract(response)
            # Should return None or handle gracefully
            if sql is not None:
                assert isinstance(sql, str)
    
    def test_strategy_result_error_status(self):
        """Test strategy result with error status."""
        result = StrategyResult(
            sample_id="error_test",
            predicted_sql=None,
            status="error",
            error_message="API timeout"
        )
        
        assert result.status == "error"
        assert result.predicted_sql is None
        assert "timeout" in result.error_message.lower()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
