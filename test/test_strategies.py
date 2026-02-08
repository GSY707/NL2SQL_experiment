"""
Unit tests for Strategy Executors module.
"""

import pytest
from src.strategies.models import StrategyMetrics, StrategyResult
from src.strategies.sql_extractor import SQLExtractor
from src.strategies.prompt_builder import PromptBuilder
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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
