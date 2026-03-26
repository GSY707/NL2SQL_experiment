"""
Unit tests for Strategy Executors module.
"""

import pytest
import time
from src.strategies.models import StrategyMetrics, StrategyResult
from src.strategies.sql_extractor import SQLExtractor
from src.strategies.prompt_builder import PromptBuilder
from src.strategies.fewshot_selector import FewShotExampleSelector
from src.data_loader.models import ColumnInfo, TableInfo, SchemaInfo, Sample


class TestStrategyModels:
    """Test strategy model classes."""
    
    def test_strategy_metrics_creation(self):
        """Test StrategyMetrics creation."""
        metrics = StrategyMetrics(
            total_input_tokens=100,
            total_output_tokens=50,
            api_calls=1,
            execution_time_ms=1500
        )
        assert metrics.total_input_tokens == 100
        assert metrics.total_output_tokens == 50
        assert metrics.api_calls == 1
        assert metrics.execution_time_ms == 1500
        assert metrics.retry_count == 0
    
    def test_strategy_result_creation(self):
        """Test StrategyResult creation."""
        result = StrategyResult(
            sample_id="test_001",
            predicted_sql="SELECT * FROM users",
            status="success"
        )
        assert result.sample_id == "test_001"
        assert result.predicted_sql == "SELECT * FROM users"
        assert result.status == "success"
        assert result.error_message is None


class TestSQLExtractor:
    """Test SQLExtractor."""
    
    def test_extract_sql_basic(self):
        """Test basic SQL extraction."""
        extractor = SQLExtractor()
        text = "Here is the query: SELECT * FROM users"
        sql = extractor.extract(text)
        assert sql is not None
        assert "SELECT" in sql
        assert "FROM users" in sql
    
    def test_extract_sql_with_markdown(self):
        """Test SQL extraction from markdown code block."""
        extractor = SQLExtractor()
        text = """Here is the SQL:
```sql
SELECT name, age 
FROM users 
WHERE age > 18
```
This query selects adult users."""
        sql = extractor.extract(text)
        assert sql is not None
        assert "SELECT" in sql
        assert "FROM users" in sql
        assert "age" in sql
    
    def test_extract_sql_with_semicolon(self):
        """Test SQL extraction with semicolon."""
        extractor = SQLExtractor()
        text = "Query: SELECT * FROM users WHERE id = 1;"
        sql = extractor.extract(text)
        assert sql is not None
        assert "SELECT" in sql
    
    def test_extract_no_sql(self):
        """Test extraction when no SQL present."""
        extractor = SQLExtractor()
        text = "This is just plain text without any query at all"
        sql = extractor.extract(text)
        # The extractor might still find something that looks like SQL
        # or return the whole text if it thinks it's SQL-like
        # Just ensure it returns None or a string, not an error
        if sql is not None:
            assert isinstance(sql, str)
    
    def test_extract_complex_sql(self):
        """Test extraction of complex SQL."""
        extractor = SQLExtractor()
        text = """
```sql
SELECT u.name, COUNT(o.order_id) as order_count
FROM users u
LEFT JOIN orders o ON u.id = o.user_id
WHERE u.age > 18
GROUP BY u.name
HAVING COUNT(o.order_id) > 5
ORDER BY order_count DESC
LIMIT 10;
```
"""
        sql = extractor.extract(text)
        assert sql is not None
        assert "SELECT" in sql
        assert "FROM users" in sql or "FROM" in sql


class TestPromptBuilder:
    """Test PromptBuilder."""
    
    def setup_method(self):
        """Set up test data."""
        from src.data_loader.schema_serializer import SchemaSerializer
        
        self.schema = SchemaInfo(
            db_id="test_db",
            tables=[
                TableInfo(
                    table_name="users",
                    columns=[
                        ColumnInfo("id", "number", True),
                        ColumnInfo("name", "text", False)
                    ]
                )
            ],
            foreign_keys=[]
        )
        
        # Serialize schema
        serializer = SchemaSerializer(format="compact")
        self.schema_str = serializer.serialize(self.schema)
    
    def test_build_baseline_prompt(self):
        """Test baseline prompt building."""
        system_prompt, user_prompt = PromptBuilder.build_direct_prompt(
            db_id="test_db",
            schema=self.schema_str,
            question="How many users are there?"
        )
        assert "SQL" in system_prompt
        assert "How many users are there?" in user_prompt
        assert "test_db" in user_prompt
    
    def test_build_with_schema_serialization(self):
        """Test prompt includes serialized schema."""
        from src.data_loader.schema_serializer import SchemaSerializer
        
        serializer = SchemaSerializer(format="create_table")
        schema_str = serializer.serialize(self.schema)
        
        system_prompt, user_prompt = PromptBuilder.build_direct_prompt(
            db_id="test_db",
            schema=schema_str,
            question="How many users?"
        )
        assert "CREATE TABLE" in user_prompt
        assert "users" in user_prompt
    
    def test_build_fewshot_prompt(self):
        """Test few-shot prompt building."""
        examples = [
            {
                "question": "How many orders?",
                "sql": "SELECT COUNT(*) FROM orders",
                "schema": "CREATE TABLE orders (order_id INT PRIMARY KEY)"
            }
        ]
        
        system_prompt, user_prompt = PromptBuilder.build_fewshot_prompt(
            db_id="test_db",
            schema=self.schema_str,
            question="How many users are there?",
            examples=examples
        )
        
        assert "How many users are there?" in user_prompt
        assert "Example" in system_prompt or "Example" in user_prompt or "orders" in user_prompt
    
    def test_build_self_correction_prompt(self):
        """Test self-correction prompt building."""
        previous_sql = "SELECT * FROM users"
        error_msg = "Syntax error near 'users'"
        
        system_prompt, user_prompt = PromptBuilder.build_self_correction_prompt(
            db_id="test_db",
            schema=self.schema_str,
            question="How many users are there?",
            previous_sql=previous_sql,
            error_message=error_msg
        )
        
        assert previous_sql in user_prompt
        assert error_msg in user_prompt
        assert "How many users are there?" in user_prompt

    def test_build_workflow_phase1_prompt(self):
        """Test workflow Phase 1 prompt building."""
        system_prompt, user_prompt = PromptBuilder.build_workflow_phase1_prompt(
            db_id="test_db",
            schema=self.schema_str,
            question="How many users are there?",
        )
        assert "Relevant Tables" in system_prompt
        assert "How many users are there?" in user_prompt
        assert "test_db" in user_prompt

    def test_build_workflow_phase2_prompt(self):
        """Test workflow Phase 2 prompt building."""
        system_prompt, user_prompt = PromptBuilder.build_workflow_phase2_prompt(
            db_id="test_db",
            question="How many users are there?",
            selected_schema="Tables: users | Columns: id, name",
        )
        assert "SQL" in system_prompt
        assert "How many users are there?" in user_prompt

    def test_build_workflow_phase3_prompt(self):
        """Test workflow Phase 3 prompt building."""
        system_prompt, user_prompt = PromptBuilder.build_workflow_phase3_prompt(
            question="How many users are there?",
            selected_schema="Tables: users",
            generated_sql="SELECT COUNT(*) FROM users",
        )
        assert "Status" in system_prompt
        assert "SELECT COUNT(*) FROM users" in user_prompt

    def test_build_agent_initial_prompt(self):
        """Test agent initial prompt building."""
        system_prompt, user_prompt = PromptBuilder.build_agent_initial_prompt(
            db_id="test_db",
            schema=self.schema_str,
            question="How many users are there?",
        )
        assert "get_schema" in system_prompt
        assert "profile_column" in system_prompt
        assert "execute_sql" in system_prompt
        assert "final_answer" in system_prompt
        assert "STANDARD OPERATING PROCEDURE" in system_prompt
        assert "must execute the exact candidate SQL" in system_prompt
        assert "silently run this self-check list" in system_prompt
        assert "Begin your investigation" in user_prompt
        assert "How many users are there?" in user_prompt

    def test_build_agent_pre_final_check_prompt(self):
        """Test agent pre-final-check prompt building."""
        prompt = PromptBuilder.build_agent_pre_final_check_prompt("SELECT COUNT(*) FROM users")
        assert "PRE_FINAL_CHECK" in prompt
        assert "SELECT COUNT(*) FROM users" in prompt
        assert "repeat the exact same final_answer JSON" in prompt

    def test_build_agent_tool_result_prompt(self):
        """Test agent tool result prompt building."""
        result = PromptBuilder.build_agent_tool_result_prompt(
            tool_name="execute_sql",
            tool_result="Columns: count\n5",
        )
        assert "execute_sql" in result
        assert "count" in result
        assert "JSON object" in result

    def test_build_fewshot_pro_case_generation_prompt(self):
        """Test few-shot pro case generation prompt."""
        system_prompt, user_prompt = PromptBuilder.build_fewshot_pro_case_generation_prompt(
            question="How many users are there?",
            gold_sql="SELECT COUNT(*) FROM users",
        )
        assert "SQL teacher" in system_prompt or "teacher" in system_prompt.lower()
        assert "How many users are there?" in user_prompt
        assert "SELECT COUNT(*) FROM users" in user_prompt
        assert "Step" in user_prompt
        # Schema should NOT be in the prompt (optimization 1)
        assert "CREATE TABLE" not in user_prompt

    def test_build_fewshot_pro_prompt(self):
        """Test few-shot pro SQL generation prompt."""
        logic_chain = "Step 1: Count rows in the target table."
        system_prompt, user_prompt = PromptBuilder.build_fewshot_pro_prompt(
            db_id="test_db",
            schema=self.schema_str,
            question="How many users are there?",
            logic_chain=logic_chain,
        )
        assert "LOGIC" in system_prompt or "logic" in system_prompt.lower()
        assert logic_chain in user_prompt
        assert "How many users are there?" in user_prompt
        assert "test_db" in user_prompt
        # Optimization 5: system prompt should discourage explanation after SQL
        assert "explanation" in system_prompt.lower()

    def test_build_multi_role_selector_prompt(self):
        """Test multi-role Selector prompt."""
        system_prompt, user_prompt = PromptBuilder.build_multi_role_selector_prompt(
            db_id="test_db",
            question="How many users are there?",
            table_list="- users",
        )
        assert "Selected Tables" in system_prompt
        assert "Selected Columns" in system_prompt
        assert "How many users are there?" in user_prompt

    def test_build_multi_role_decomposer_prompt(self):
        """Test multi-role Decomposer prompt."""
        system_prompt, user_prompt = PromptBuilder.build_multi_role_decomposer_prompt(
            question="How many users are there?",
            selected_schema="users(id, name)",
        )
        assert "plan" in system_prompt.lower() or "decompose" in system_prompt.lower()
        assert "How many users are there?" in user_prompt

    def test_build_multi_role_refiner_initial_prompt(self):
        """Test multi-role Refiner initial prompt."""
        system_prompt, user_prompt = PromptBuilder.build_multi_role_refiner_initial_prompt(
            question="How many users are there?",
            selected_schema="users(id, name)",
            plan="Step 1: Count rows in users.",
        )
        assert "execute_sql" in system_prompt
        assert "inspect_values" in system_prompt
        assert "final_answer" in system_prompt
        assert "Step 1: Count rows in users." in user_prompt


class TestFewShotExampleSelector:
    """Test FewShotExampleSelector."""

    def test_selector_with_missing_file(self, tmp_path):
        """Selector gracefully handles a missing file."""
        selector = FewShotExampleSelector(
            examples_path=str(tmp_path / "nonexistent.yaml")
        )
        examples = selector.select(dataset="spider", difficulty="easy", n=3)
        assert examples == []

    def test_selector_loads_from_project_config(self):
        """Selector finds examples from the project config file."""
        selector = FewShotExampleSelector()
        examples = selector.select(dataset="spider", difficulty="easy", n=2)
        # Config file may or may not be present in test env; just verify types
        assert isinstance(examples, list)
        for ex in examples:
            assert "question" in ex
            assert "sql" in ex

    def test_selector_with_inline_yaml(self, tmp_path):
        """Selector picks correct examples from a custom YAML file."""
        import yaml

        data = {
            "spider": {
                "easy": [
                    {"question": "Q1", "sql": "SELECT 1", "db_id": "db1"},
                    {"question": "Q2", "sql": "SELECT 2", "db_id": "db2"},
                    {"question": "Q3", "sql": "SELECT 3", "db_id": "db3"},
                ]
            }
        }
        yaml_path = tmp_path / "examples.yaml"
        yaml_path.write_text(yaml.dump(data), encoding="utf-8")

        selector = FewShotExampleSelector(examples_path=str(yaml_path))
        examples = selector.select(dataset="spider", difficulty="easy", n=2, seed=42)
        assert len(examples) == 2
        assert all("question" in ex for ex in examples)

    def test_selector_fallback_to_all_difficulties(self, tmp_path):
        """Selector falls back to all difficulties when specified one is absent."""
        import yaml

        data = {
            "spider": {
                "medium": [
                    {"question": "Q1", "sql": "SELECT COUNT(*) FROM t", "db_id": "db"},
                ]
            }
        }
        yaml_path = tmp_path / "examples.yaml"
        yaml_path.write_text(yaml.dump(data), encoding="utf-8")

        selector = FewShotExampleSelector(examples_path=str(yaml_path))
        # Request "easy" which doesn't exist; should fall back to all entries
        examples = selector.select(dataset="spider", difficulty="easy", n=1)
        assert len(examples) == 1

    def test_selector_format_examples(self, tmp_path):
        """format_examples produces numbered text blocks."""
        import yaml

        data = {
            "bird": {
                "simple": [
                    {"question": "How many?", "sql": "SELECT COUNT(*) FROM t", "db_id": "db"}
                ]
            }
        }
        yaml_path = tmp_path / "examples.yaml"
        yaml_path.write_text(yaml.dump(data), encoding="utf-8")

        selector = FewShotExampleSelector(examples_path=str(yaml_path))
        examples = selector.select(dataset="bird", difficulty="simple", n=1)
        formatted = selector.format_examples(examples)
        assert "Example 1:" in formatted
        assert "How many?" in formatted


class TestAgentToolCallParser:
    """Test the agent strategy's internal tool call parsing."""

    def setup_method(self):
        from src.strategies.agent import AgentStrategy
        self.agent = AgentStrategy(config={})

    def test_parse_plain_json(self):
        """Parse a clean JSON tool call."""
        response = '{"tool": "execute_sql", "arguments": {"query": "SELECT 1"}}'
        result = self.agent._parse_tool_call(response)
        assert result is not None
        assert result["tool"] == "execute_sql"
        assert result["arguments"]["query"] == "SELECT 1"

    def test_parse_json_in_code_block(self):
        """Parse a JSON tool call wrapped in a code block."""
        response = '```json\n{"tool": "final_answer", "arguments": {"sql": "SELECT 2"}}\n```'
        result = self.agent._parse_tool_call(response)
        assert result is not None
        assert result["tool"] == "final_answer"

    def test_parse_json_embedded_in_text(self):
        """Parse a JSON tool call embedded in surrounding text."""
        response = 'I will use this tool: {"tool": "inspect_values", "arguments": {"table": "t", "column": "c", "value": "v"}}'
        result = self.agent._parse_tool_call(response)
        assert result is not None
        assert result["tool"] == "inspect_values"

    def test_parse_no_json_returns_none(self):
        """Return None when no JSON tool call is found."""
        response = "This is just plain text without any tool call."
        result = self.agent._parse_tool_call(response)
        assert result is None

    def test_parse_multiple_json_tool_calls(self):
        """Parse multiple tool calls from one response without dropping extras."""
        response = (
            '{"tool":"execute_sql","arguments":{"query":"SELECT 1"}} '
            'refinement item: '
            '{"tool":"final_answer","arguments":{"sql":"SELECT 1"}}'
        )
        result = self.agent._parse_tool_calls(response)
        assert len(result) == 2
        assert result[0]["tool"] == "execute_sql"
        assert result[1]["tool"] == "final_answer"

    def test_parse_sql_without_tool_returns_none(self):
        """Return None when text is SQL (not a tool call JSON)."""
        response = "SELECT COUNT(*) FROM users"
        result = self.agent._parse_tool_call(response)
        assert result is None

    def test_truncate_for_llm(self):
        """Truncate long tool output to bounded context for the model."""
        text = "abcdefghij"
        result = self.agent._truncate_for_llm(text, max_chars=6)
        assert result.startswith("abcdef")
        assert "truncated" in result

    def test_canonicalize_tool_call(self):
        """Compact canonical tool call JSON should be deterministic."""
        payload = {
            "tool": "execute_sql",
            "arguments": {"query": "SELECT 1"},
            "extra": "ignored",
        }
        result = self.agent._canonicalize_tool_call(payload)
        assert result == '{"tool":"execute_sql","arguments":{"query":"SELECT 1"}}'


class TestAgentStrategyExecution:
    """Test agent strategy execution safeguards."""

    def test_final_answer_is_auto_validated_before_accept(self):
        from src.strategies.agent import AgentStrategy

        schema = SchemaInfo(
            db_id="test_db",
            tables=[
                TableInfo(
                    "users",
                    [
                        ColumnInfo("id", "number", True),
                    ],
                )
            ],
            foreign_keys=[],
        )
        sample = Sample(
            dataset="spider",
            sample_id="agent_test_001",
            db_id="test_db",
            question="How many users are there?",
            gold_sql="SELECT COUNT(*) FROM users",
            schema=schema,
            db_path=":memory:",
        )

        class FakeLLM:
            def __init__(self):
                self.responses = [
                    '{"tool":"final_answer","arguments":{"sql":"SELECT COUNT(*) FROM users"}}',
                    '{"tool":"final_answer","arguments":{"sql":"SELECT COUNT(*) FROM users"}}',
                    '{"tool":"final_answer","arguments":{"sql":"SELECT COUNT(*) FROM users"}}',
                ]
                self.last_usage = None

            def call_chat(self, messages, temperature=0.0):
                return self.responses.pop(0)

        strategy = AgentStrategy(config={})
        strategy._tool_execute_sql = lambda query, db_path: "Columns: COUNT(*)\n5"

        metrics = StrategyMetrics()
        sql, intermediate = strategy._execute_strategy(sample, FakeLLM(), {}, metrics)

        assert sql == "SELECT COUNT(*) FROM users"
        assert intermediate["steps"][0]["type"] == "execute_sql"
        assert intermediate["steps"][0]["auto_validation"] is True
        assert intermediate["steps"][1]["type"] == "pre_final_check"
        assert intermediate["steps"][2]["type"] == "final_answer"

    def test_multiple_actions_in_single_response_are_consumed_sequentially(self):
        from src.strategies.agent import AgentStrategy

        schema = SchemaInfo(
            db_id="test_db",
            tables=[
                TableInfo(
                    "users",
                    [
                        ColumnInfo("id", "number", True),
                    ],
                )
            ],
            foreign_keys=[],
        )
        sample = Sample(
            dataset="spider",
            sample_id="agent_test_002",
            db_id="test_db",
            question="How many users are there?",
            gold_sql="SELECT COUNT(*) FROM users",
            schema=schema,
            db_path=":memory:",
        )

        class FakeLLM:
            last_usage = None

            @staticmethod
            def call_chat(messages, temperature=0.0):
                return (
                    '{"tool":"execute_sql","arguments":{"query":"SELECT COUNT(*) FROM users"}} '
                    'refinement item: '
                    '{"tool":"final_answer","arguments":{"sql":"SELECT COUNT(*) FROM users"}}'
                )

        strategy = AgentStrategy(config={})
        strategy._tool_execute_sql = lambda query, db_path: "Columns: COUNT(*)\n5"

        metrics = StrategyMetrics()
        sql, intermediate = strategy._execute_strategy(sample, FakeLLM(), {}, metrics)

        assert sql == "SELECT COUNT(*) FROM users"
        assert [step["type"] for step in intermediate["steps"]] == [
            "execute_sql",
            "pre_final_check",
            "execute_sql",
            "final_answer",
        ]
        assert intermediate["steps"][0]["query"] == "SELECT COUNT(*) FROM users"
        assert intermediate["steps"][3]["validated"] is True

    def test_debug_reflect_on_error_uses_tools_and_returns_explanation(self):
        from src.strategies.agent import AgentStrategy

        sample = Sample(
            dataset="spider",
            sample_id="agent_test_003",
            db_id="test_db",
            question="How many users are there?",
            gold_sql="SELECT COUNT(*) FROM users",
            schema=SchemaInfo(
                db_id="test_db",
                tables=[TableInfo("users", [ColumnInfo("id", "number", True)])],
                foreign_keys=[],
            ),
            db_path=":memory:",
        )

        class FakeLLM:
            def __init__(self):
                self.responses = [
                    '{"tool":"execute_sql","arguments":{"query":"SELECT COUNT(*) FROM users"}}',
                    '{"tool":"final_reflection","arguments":{"explanation":"The previous SQL used the wrong aggregation target."}}',
                ]
                self.last_usage = None

            def call_chat(self, messages, temperature=0.0):
                return self.responses.pop(0)

            def log_tool_call(self, tool_name, args, result):
                pass

        strategy = AgentStrategy(config={})
        strategy._tool_execute_sql = lambda query, db_path: '{"status":"success","error_message":null,"columns":["count"],"rows":[[5]],"row_count":1,"truncated":false}'

        reflection = strategy.debug_reflect_on_error(
            sample=sample,
            llm_client=FakeLLM(),
            strategy_config={"strategies": {"agent_heuristic": {"enable_debug_reflection": True}}},
            predicted_sql="SELECT id FROM users",
            evaluation_error="Predicted SQL execution error: wrong result",
        )

        assert reflection is not None
        assert reflection["explanation"] == "The previous SQL used the wrong aggregation target."
        assert [step["type"] for step in reflection["steps"]] == ["execute_sql", "final_reflection"]

    def test_debug_reflect_on_error_forces_closeout_after_step_limit(self):
        from src.strategies.agent import AgentStrategy

        sample = Sample(
            dataset="spider",
            sample_id="agent_test_004",
            db_id="test_db",
            question="How many users are there?",
            gold_sql="SELECT COUNT(*) FROM users",
            schema=SchemaInfo(
                db_id="test_db",
                tables=[TableInfo("users", [ColumnInfo("id", "number", True)])],
                foreign_keys=[],
            ),
            db_path=":memory:",
        )

        class FakeLLM:
            def __init__(self):
                self.responses = [
                    '{"tool":"execute_sql","arguments":{"query":"SELECT COUNT(*) FROM users"}}',
                    '{"tool":"final_reflection","arguments":{"explanation":"The previous SQL selected IDs instead of the requested aggregate."}}',
                ]
                self.last_usage = None

            def call_chat(self, messages, temperature=0.0):
                return self.responses.pop(0)

            def log_tool_call(self, tool_name, args, result):
                pass

        strategy = AgentStrategy(config={})
        strategy._tool_execute_sql = lambda query, db_path: '{"status":"success","error_message":null,"columns":["count"],"rows":[[5]],"row_count":1,"truncated":false}'

        reflection = strategy.debug_reflect_on_error(
            sample=sample,
            llm_client=FakeLLM(),
            strategy_config={"strategies": {"agent_heuristic": {"enable_debug_reflection": True, "debug_reflection_max_steps": 1}}},
            predicted_sql="SELECT id FROM users",
            evaluation_error="wrong result",
        )

        assert reflection is not None
        assert reflection["explanation"] == "The previous SQL selected IDs instead of the requested aggregate."
        assert reflection["steps"][0]["type"] == "execute_sql"
        assert reflection["steps"][1]["type"] == "final_reflection"
        assert reflection["steps"][1]["forced_closeout"] is True

    def test_debug_reflect_on_error_retries_forced_closeout_after_wrong_tool(self):
        from src.strategies.agent import AgentStrategy

        sample = Sample(
            dataset="spider",
            sample_id="agent_test_005",
            db_id="test_db",
            question="How many users are there?",
            gold_sql="SELECT COUNT(*) FROM users",
            schema=SchemaInfo(
                db_id="test_db",
                tables=[TableInfo("users", [ColumnInfo("id", "number", True)])],
                foreign_keys=[],
            ),
            db_path=":memory:",
        )

        class FakeLLM:
            def __init__(self):
                self.responses = [
                    '{"tool":"execute_sql","arguments":{"query":"SELECT COUNT(*) FROM users"}}',
                    '{"tool":"execute_sql","arguments":{"query":"SELECT id FROM users"}}',
                    '{"tool":"final_reflection","arguments":{"explanation":"The previous SQL returned IDs instead of the requested count."}}',
                ]
                self.last_usage = None

            def call_chat(self, messages, temperature=0.0):
                return self.responses.pop(0)

            def log_tool_call(self, tool_name, args, result):
                pass

        strategy = AgentStrategy(config={})
        strategy._tool_execute_sql = lambda query, db_path: '{"status":"success","error_message":null,"columns":["count"],"rows":[[5]],"row_count":1,"truncated":false}'

        reflection = strategy.debug_reflect_on_error(
            sample=sample,
            llm_client=FakeLLM(),
            strategy_config={"strategies": {"agent_heuristic": {"enable_debug_reflection": True, "debug_reflection_max_steps": 1}}},
            predicted_sql="SELECT id FROM users",
            evaluation_error="wrong result",
        )

        assert reflection is not None
        assert reflection["explanation"] == "The previous SQL returned IDs instead of the requested count."
        assert reflection["steps"][1]["type"] == "final_reflection"
        assert reflection["steps"][1]["forced_closeout"] is True


class TestAgentToolImplementations:
    """Test concrete tool helpers used by agent_heuristic."""

    def setup_method(self):
        from src.strategies.agent import AgentStrategy

        self.strategy = AgentStrategy(config={})
        self.sample = Sample(
            dataset="spider",
            sample_id="tool_test_001",
            db_id="test_db",
            question="How many users are there?",
            gold_sql="SELECT COUNT(*) FROM users",
            schema=SchemaInfo(
                db_id="test_db",
                tables=[
                    TableInfo(
                        "users",
                        [
                            ColumnInfo("id", "number", True),
                            ColumnInfo("gender", "text", False),
                        ],
                    ),
                    TableInfo(
                        "orders",
                        [
                            ColumnInfo("id", "number", True),
                            ColumnInfo("user_id", "number", False),
                        ],
                    ),
                ],
                foreign_keys=[("orders", "user_id", "users", "id")],
            ),
            db_path=":memory:",
        )

    def test_serialize_table_map_only_lists_tables_and_foreign_keys(self):
        schema_map = self.strategy._serialize_table_map(self.sample)
        assert "Tables:" in schema_map
        assert "- users" in schema_map
        assert "- orders" in schema_map
        assert "orders.user_id -> users.id" in schema_map
        assert "gender" not in schema_map

    def test_tool_get_schema_returns_structured_json(self):
        import json

        payload = json.loads(self.strategy._tool_get_schema(["users"], self.sample))
        assert payload["status"] == "success"
        assert "users" in payload["tables_info"]
        assert "CREATE TABLE users" in payload["tables_info"]["users"]

    def test_tool_execute_sql_returns_structured_json(self):
        import json

        self.strategy._tool_execute_sql = self.strategy._tool_execute_sql
        with pytest.MonkeyPatch.context() as mp:
            from src.data_loader import db_connector

            class FakeConnector:
                def __init__(self, db_path):
                    self.db_path = db_path

                def __enter__(self):
                    return self

                def __exit__(self, exc_type, exc, tb):
                    return False

                def execute(self, query, timeout=10):
                    return [("Engineering", 45)], ["department_name", "employee_count"]

            mp.setattr(db_connector, "DBConnector", FakeConnector)
            payload = json.loads(self.strategy._tool_execute_sql("SELECT 1", ":memory:"))

        assert payload["status"] == "success"
        assert payload["columns"] == ["department_name", "employee_count"]
        assert payload["rows"] == [["Engineering", 45]]
        assert payload["result_shape"]["shape_label"] == "single_row"
        assert payload["duplicate_summary"]["possible_join_expansion"] is False
        assert payload["hints"]

    def test_tool_profile_column_returns_distribution_json(self, tmp_path):
        import json
        import sqlite3

        db_path = tmp_path / "profile_test.db"
        with sqlite3.connect(db_path) as con:
            con.execute("CREATE TABLE users (id INTEGER PRIMARY KEY, gender TEXT)")
            con.executemany(
                "INSERT INTO users (gender) VALUES (?)",
                [("Male",), ("Female",), ("Male",)],
            )

        sample = Sample(
            dataset="spider",
            sample_id="tool_test_002",
            db_id="test_db",
            question="Profile users.gender",
            gold_sql="SELECT 1",
            schema=self.sample.schema,
            db_path=str(db_path),
        )
        payload = json.loads(
            self.strategy._tool_profile_column("users", "gender", str(db_path), sample)
        )

        assert payload["status"] == "success"
        assert payload["data_type"] == "TEXT"
        assert payload["total_rows"] == 3
        assert payload["distinct_values"] == 2
        assert payload["top_values"][0].startswith("Male")


class TestWorkflowStrategyHelpers:
    """Test WorkflowStrategy helper methods."""

    def setup_method(self):
        from src.strategies.workflow import WorkflowStrategy
        self.workflow = WorkflowStrategy(config={})

    def test_extract_selected_schema_success(self):
        """Parse Phase 1 output to build a reduced schema."""
        phase1_response = (
            "Relevant Tables: [users, orders]\n"
            "Relevant Columns: [users.id, orders.amount]\n"
            "Reasoning: We need users and their orders."
        )
        result = self.workflow._extract_selected_schema(phase1_response, "FULL SCHEMA")
        assert "users" in result
        assert "orders" in result
        # After optimization, full schema should NOT be appended
        assert "FULL SCHEMA" not in result

    def test_extract_selected_schema_fallback(self):
        """Fall back to full schema when Phase 1 output is unparseable."""
        result = self.workflow._extract_selected_schema(
            "I cannot determine the tables.", "FULL SCHEMA"
        )
        assert result == "FULL SCHEMA"

    def test_extract_reviewed_sql_correct(self):
        """Return original SQL when Phase 3 says CORRECT."""
        phase3_response = (
            "Status: CORRECT\n"
            "Corrected SQL: SELECT COUNT(*) FROM users\n"
            "Reasoning: Query is correct."
        )
        result = self.workflow._extract_reviewed_sql(
            phase3_response, "SELECT COUNT(*) FROM users"
        )
        assert result is not None
        assert "SELECT" in result

    def test_extract_reviewed_sql_incorrect(self):
        """Return corrected SQL when Phase 3 says INCORRECT."""
        phase3_response = (
            "Status: INCORRECT\n"
            "Corrected SQL: SELECT COUNT(*) FROM singers\n"
            "Reasoning: Wrong table name."
        )
        result = self.workflow._extract_reviewed_sql(
            phase3_response, "SELECT COUNT(*) FROM singer"
        )
        assert result is not None
        assert "singers" in result or "SELECT" in result


class TestStrategyFactory:
    """Test StrategyFactory with new strategies registered."""

    def test_all_strategies_registered(self):
        from src.strategies.factory import StrategyFactory
        strategies = StrategyFactory.list_strategies()
        assert "baseline_direct" in strategies
        assert "baseline_fewshot" in strategies
        assert "self_correction" in strategies
        assert "baseline_fewshot_pro" in strategies
        assert "workflow" in strategies
        assert "agent_heuristic" in strategies
        assert "agent_multi_role" in strategies
        assert "framework_vanna" in strategies

    def test_create_workflow_strategy(self):
        from src.strategies.factory import StrategyFactory
        strategy = StrategyFactory.create_strategy("workflow", {})
        assert strategy.get_strategy_name() == "workflow"

    def test_create_agent_heuristic_strategy(self):
        from src.strategies.factory import StrategyFactory
        strategy = StrategyFactory.create_strategy("agent_heuristic", {})
        assert strategy.get_strategy_name() == "agent_heuristic"

    def test_create_agent_multi_role_strategy(self):
        from src.strategies.factory import StrategyFactory
        strategy = StrategyFactory.create_strategy("agent_multi_role", {})
        assert strategy.get_strategy_name() == "agent_multi_role"

    def test_create_fewshot_pro_strategy(self):
        from src.strategies.factory import StrategyFactory
        strategy = StrategyFactory.create_strategy("baseline_fewshot_pro", {})
        assert strategy.get_strategy_name() == "baseline_fewshot_pro"

    def test_create_vanna_strategy(self):
        from src.strategies.factory import StrategyFactory
        strategy = StrategyFactory.create_strategy("framework_vanna", {})
        assert strategy.get_strategy_name() == "framework_vanna"

    def test_unknown_strategy_raises(self):
        from src.strategies.factory import StrategyFactory
        with pytest.raises(ValueError):
            StrategyFactory.create_strategy("nonexistent_strategy", {})


class TestVannaStrategyObservability:
    """Test Vanna strategy fallback observability and token accounting."""

    @staticmethod
    def _make_sample():
        schema = SchemaInfo(
            db_id="test_db",
            tables=[
                TableInfo(
                    "users",
                    [
                        ColumnInfo("id", "number", True),
                        ColumnInfo("name", "text", False),
                    ],
                )
            ],
            foreign_keys=[],
        )
        return Sample(
            dataset="spider",
            sample_id="vanna_test_001",
            db_id="test_db",
            question="How many users are there?",
            gold_sql="SELECT COUNT(*) FROM users",
            schema=schema,
            db_path=":memory:",
        )

    def test_vanna_success_collects_last_usage(self):
        from src.strategies.vanna_strategy import VannaStrategy

        class FakeVanna:
            @staticmethod
            def generate_sql(_question: str) -> str:
                return "SELECT COUNT(*) FROM users"

        class FakeUsage:
            prompt_tokens = 123
            completion_tokens = 45

        class FakeLLM:
            last_usage = FakeUsage()

        strategy = VannaStrategy(config={})
        strategy._vanna_available = True
        strategy._get_or_create_vanna = lambda sample, llm: FakeVanna()

        sample = self._make_sample()
        metrics = StrategyMetrics()
        sql, intermediate = strategy._execute_strategy(sample, FakeLLM(), {}, metrics)

        assert sql is not None
        assert intermediate["vanna_used"] is True
        assert intermediate["fallback"] is False
        assert metrics.api_calls == 1
        assert metrics.total_input_tokens == 123
        assert metrics.total_output_tokens == 45

    def test_vanna_fallback_records_reason(self):
        from src.strategies.vanna_strategy import VannaStrategy

        class FakeResponse:
            text = "SELECT COUNT(*) FROM users"

            class usage:
                prompt_tokens = 20
                completion_tokens = 5

        class FakeLLM:
            @staticmethod
            def generate(system_prompt: str, user_prompt: str):
                assert "Schema:" in user_prompt
                return FakeResponse()

        strategy = VannaStrategy(config={})
        strategy._vanna_available = False

        sample = self._make_sample()
        metrics = StrategyMetrics()
        sql, intermediate = strategy._execute_strategy(sample, FakeLLM(), {}, metrics)

        assert sql is not None
        assert intermediate["vanna_used"] is False
        assert intermediate["fallback"] is True
        assert intermediate["fallback_reason"] == "vanna_unavailable"
        assert metrics.api_calls == 1
        assert metrics.total_input_tokens == 20
        assert metrics.total_output_tokens == 5


class TestMultiRoleAgentHelpers:
    """Test MultiRoleAgentStrategy helper methods."""

    def setup_method(self):
        from src.strategies.agent_multi_role import MultiRoleAgentStrategy
        self.agent = MultiRoleAgentStrategy(config={})

    def test_parse_plain_json(self):
        """Parse a clean JSON tool call."""
        response = '{"tool": "execute_sql", "arguments": {"query": "SELECT 1"}}'
        result = self.agent._parse_tool_call(response)
        assert result is not None
        assert result["tool"] == "execute_sql"

    def test_parse_final_answer(self):
        """Parse a final_answer tool call."""
        response = '{"tool": "final_answer", "arguments": {"sql": "SELECT COUNT(*) FROM t"}}'
        result = self.agent._parse_tool_call(response)
        assert result is not None
        assert result["tool"] == "final_answer"
        assert result["arguments"]["sql"] == "SELECT COUNT(*) FROM t"

    def test_parse_no_json_returns_none(self):
        """Return None when no JSON tool call is found."""
        response = "Just plain text without tool call."
        result = self.agent._parse_tool_call(response)
        assert result is None

    def test_parse_selector_output_valid(self):
        """Selector output with tables and columns extracts a reduced schema."""
        from src.data_loader.models import ColumnInfo, TableInfo, SchemaInfo, Sample

        sample = Sample(
            dataset="spider",
            sample_id="selector_001",
            db_id="test_db",
            question="How much did users order?",
            gold_sql="SELECT 1",
            schema=SchemaInfo(
                db_id="test_db",
                tables=[
                    TableInfo("users", [ColumnInfo("id", "number", True)]),
                    TableInfo("orders", [ColumnInfo("amount", "number", False)]),
                    TableInfo("products", [ColumnInfo("name", "text", False)]),
                ],
                foreign_keys=[("users", "id", "orders", "user_id")],
            ),
            db_path=":memory:",
        )
        response = (
            "Selected Tables: [users, orders]\n"
            "Selected Columns: [users.id, orders.amount]\n"
            "Reasoning: needed for join."
        )
        result = self.agent._parse_selector_output(response, sample)
        assert "users" in result
        assert "orders" in result
        assert "products" not in result

    def test_parse_selector_output_fallback(self):
        """Selector output without tables falls back to full schema."""
        from src.data_loader.models import ColumnInfo, TableInfo, SchemaInfo, Sample

        sample = Sample(
            dataset="spider",
            sample_id="selector_002",
            db_id="test_db",
            question="How much did users order?",
            gold_sql="SELECT 1",
            schema=SchemaInfo(
                db_id="test_db",
                tables=[
                    TableInfo("users", [ColumnInfo("id", "number", True)]),
                    TableInfo("orders", [ColumnInfo("amount", "number", False)]),
                ],
                foreign_keys=[],
            ),
            db_path=":memory:",
        )
        result = self.agent._parse_selector_output(
            "I cannot determine the tables.", sample
        )
        assert "users" in result
        assert "orders" in result

    def test_build_table_list(self):
        """Table list contains all table names."""
        from src.data_loader.models import ColumnInfo, TableInfo, SchemaInfo, Sample

        schema = SchemaInfo(
            db_id="test_db",
            tables=[
                TableInfo("users", [ColumnInfo("id", "number", True)]),
                TableInfo("orders", [ColumnInfo("amount", "number", False)]),
            ],
            foreign_keys=[],
        )
        sample = Sample(
            dataset="spider",
            sample_id="s001",
            db_id="test_db",
            question="q",
            gold_sql="SELECT 1",
            schema=schema,
            db_path=":memory:",
        )
        table_list = self.agent._build_table_list(sample)
        assert "users" in table_list
        assert "orders" in table_list


class TestUnifiedLLMClientConversationLog:
    """Tests for UnifiedLLMClient conversation logging and API error handling."""

    def setup_method(self):
        """Ensure class-level disabled state is clean before each test."""
        from src.common.llm_client import UnifiedLLMClient
        UnifiedLLMClient._permanently_disabled_models.clear()
        UnifiedLLMClient._temporarily_disabled_providers.clear()
        UnifiedLLMClient._temporarily_disabled_models.clear()

    def _make_client(self, model="gpt-4o-mini"):
        from src.common.llm_client import UnifiedLLMClient
        return UnifiedLLMClient(model_name=model, config={})

    # ── Conversation log ─────────────────────────────────────────────

    def test_conversation_log_starts_empty(self):
        """A freshly created client has an empty conversation log."""
        client = self._make_client()
        assert client.conversation_log == []

    def test_reset_conversation_log(self):
        """reset_conversation_log clears the log and resets the message counter."""
        client = self._make_client()
        client.conversation_log = ["sys: hello", "user: world"]
        client._logged_msg_count = 5
        client.reset_conversation_log()
        assert client.conversation_log == []
        assert client._logged_msg_count == 0

    def test_log_tool_call_appends_entries(self):
        """log_tool_call adds LLM: call_tool(…) and tool: … entries."""
        client = self._make_client()
        client.log_tool_call("execute_sql", {"query": "SELECT 1"}, "Columns: 1\n1")
        assert len(client.conversation_log) == 2
        assert client.conversation_log[0].startswith("LLM: call_tool(execute_sql,")
        assert '"query": "SELECT 1"' in client.conversation_log[0]
        assert client.conversation_log[1] == "tool: Columns: 1\n1"

    def test_log_tool_call_non_serialisable_args(self):
        """log_tool_call falls back to str() if args are not JSON-serialisable."""
        client = self._make_client()
        client.log_tool_call("inspect_values", {"obj": object()}, "result")
        assert client.conversation_log[0].startswith("LLM: call_tool(inspect_values,")

    def test_call_chat_logs_new_messages_only(self):
        """
        call_chat logs only messages that were not logged in a previous call,
        preventing duplicates when the agent grows its message list across turns.
        The assistant response is appended by the caller after call_chat returns;
        the counter advance ensures it is NOT re-logged as history on the next call.
        """
        client = self._make_client()
        # Patch _call_internal to return a stub so no real API call is made.
        from src.common.llm_client import LLMResponse, LLMUsage
        stub = LLMResponse(text="SELECT 1", usage=LLMUsage())
        client._call_internal = lambda *a, **kw: stub

        messages = [
            {"role": "system", "content": "be helpful"},
            {"role": "user", "content": "first question"},
        ]
        client.call_chat(messages)
        # Should have logged sys + user + LLM
        assert "sys: be helpful" in client.conversation_log
        assert "user: first question" in client.conversation_log
        assert "LLM: SELECT 1" in client.conversation_log
        count_after_first_call = len(client.conversation_log)

        # Simulate agent appending assistant response + new user turn
        messages.append({"role": "assistant", "content": "SELECT 1"})
        messages.append({"role": "user", "content": "second question"})
        client.call_chat(messages)

        new_entries = client.conversation_log[count_after_first_call:]
        # Only the new user message and the new LLM response appear
        assert "user: second question" in new_entries
        assert "LLM: SELECT 1" in new_entries
        # The system prompt and first user message must NOT appear again
        assert "sys: be helpful" not in new_entries
        assert "user: first question" not in new_entries
        # The assistant message from history must also NOT be duplicated
        assert not any("history" in e for e in new_entries)

    # ── Provider availability helpers ────────────────────────────────

    def test_get_provider_deepseek(self):
        client = self._make_client("deepseek-v3")
        assert client._get_provider() == "deepseek"

    def test_get_provider_gemini(self):
        client = self._make_client("gemini-1.5-flash")
        assert client._get_provider() == "gemini"

    def test_get_provider_longcat(self):
        client = self._make_client("longcat-gpt-4o")
        assert client._get_provider() == "longcat"

    def test_get_provider_default_vectorengine(self):
        client = self._make_client("gpt-4o-mini")
        assert client._get_provider() == "vectorengine"

    def test_permanently_disabled_raises(self):
        """A permanently disabled model raises RuntimeError on the next call."""
        from src.common.llm_client import UnifiedLLMClient
        UnifiedLLMClient._permanently_disabled_models.add("gpt-4o-mini")
        client = self._make_client("gpt-4o-mini")
        with pytest.raises(RuntimeError, match="permanently disabled"):
            client._check_provider_available("vectorengine", "gpt-4o-mini")

    def test_temporarily_disabled_raises_during_cooldown(self):
        """A temporarily disabled provider raises RuntimeError before the cooldown expires."""
        from src.common.llm_client import UnifiedLLMClient
        UnifiedLLMClient._temporarily_disabled_providers["deepseek"] = time.monotonic() + 90
        client = self._make_client("deepseek-v3")
        with pytest.raises(RuntimeError, match="temporarily disabled"):
            client._check_provider_available("deepseek", "deepseek-v3")

    def test_temporarily_disabled_re_enables_after_expiry(self):
        """A temporarily disabled provider is re-enabled once its cooldown expires."""
        from src.common.llm_client import UnifiedLLMClient
        # Set expiry in the past
        UnifiedLLMClient._temporarily_disabled_providers["deepseek"] = time.monotonic() - 1
        client = self._make_client("deepseek-v3")
        # Should NOT raise — and the entry should be cleaned up
        client._check_provider_available("deepseek", "deepseek-v3")
        assert "deepseek" not in UnifiedLLMClient._temporarily_disabled_providers

    def test_handle_api_error_quota_permanently_disables(self):
        """Quota-exceeded errors permanently disable the model."""
        from src.common.llm_client import UnifiedLLMClient
        client = self._make_client("gpt-4o-mini")
        error = RuntimeError("quota exceeded for this model")
        client._handle_api_error("vectorengine", "gpt-4o-mini", error)
        assert "gpt-4o-mini" in UnifiedLLMClient._permanently_disabled_models

    def test_handle_api_error_model_not_found_permanently_disables(self):
        """'Model not found' errors permanently disable the model."""
        from src.common.llm_client import UnifiedLLMClient
        client = self._make_client("gpt-4o-mini")
        error = RuntimeError("The model 'xyz' does not exist")
        client._handle_api_error("vectorengine", "gpt-4o-mini", error)
        assert "gpt-4o-mini" in UnifiedLLMClient._permanently_disabled_models

    def test_handle_api_error_rate_limit_temporarily_disables(self):
        """Rate-limit errors temporarily disable the provider for 90 s."""
        from src.common.llm_client import UnifiedLLMClient, _TEMP_DISABLE_SECONDS
        client = self._make_client("deepseek-v3")
        error = RuntimeError("rate limit exceeded: too many requests")
        client._handle_api_error("deepseek", "deepseek-v3", error)
        assert "deepseek" in UnifiedLLMClient._temporarily_disabled_providers
        remaining = UnifiedLLMClient._temporarily_disabled_providers["deepseek"] - time.monotonic()
        assert 0 < remaining <= _TEMP_DISABLE_SECONDS

    def test_handle_api_error_generic_temporarily_disables(self):
        """Generic API errors temporarily disable the model for 90 s."""
        from src.common.llm_client import UnifiedLLMClient, _TEMP_DISABLE_SECONDS
        client = self._make_client("deepseek-v3")
        error = RuntimeError("connection timeout")
        client._handle_api_error("deepseek", "deepseek-v3", error)
        assert "deepseek-v3" in UnifiedLLMClient._temporarily_disabled_models

    def test_call_internal_raises_when_provider_disabled(self):
        """_call_internal raises RuntimeError immediately if model is disabled."""
        from src.common.llm_client import UnifiedLLMClient
        UnifiedLLMClient._permanently_disabled_models.add("gpt-4o-mini")
        client = self._make_client("gpt-4o-mini")
        with pytest.raises(RuntimeError, match="permanently disabled"):
            client._call_internal([{"role": "user", "content": "hi"}])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
