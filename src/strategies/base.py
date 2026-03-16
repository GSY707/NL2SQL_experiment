"""
Base Strategy Executor

Abstract base class for all strategy executors.
"""

import logging
import re
import sqlite3
import time
from abc import ABC, abstractmethod
from typing import Any

from ..data_loader.models import Sample
from ..data_loader.schema_serializer import SchemaSerializer
from .models import StrategyResult, StrategyMetrics
from .sql_extractor import SQLExtractor

logger = logging.getLogger(__name__)

# Safe identifier pattern for SQL tool calls (letters, digits, underscores, spaces)
_VALID_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_ ]*$")

# Maximum rows returned by execute_sql to keep context manageable
_MAX_TOOL_ROWS = 5


class BaseStrategyExecutor(ABC):
    """Abstract base class for strategy executors."""
    
    def __init__(self, config: dict[str, Any]):
        """
        Initialize executor.
        
        Args:
            config: Strategy configuration
        """
        self.config = config
        self.sql_extractor = SQLExtractor()
        
        # Initialize schema serializer
        schema_format = config.get("strategies", {}).get("schema_format", "create_table")
        self.schema_serializer = SchemaSerializer(format=schema_format)
    
    @abstractmethod
    def get_strategy_name(self) -> str:
        """Get strategy name."""
        pass
    
    def execute(
        self,
        sample: Sample,
        llm_client: Any,
        strategy_config: dict[str, Any]
    ) -> StrategyResult:
        """
        Execute strategy on a sample.
        
        Args:
            sample: Sample to process
            llm_client: LLM client instance
            strategy_config: Strategy-specific configuration
            
        Returns:
            StrategyResult
        """
        start_time = time.time()
        metrics = StrategyMetrics()
        intermediate = {}  # Initialize to ensure it always exists
        
        try:
            # Execute strategy-specific logic
            predicted_sql, intermediate = self._execute_strategy(
                sample,
                llm_client,
                strategy_config,
                metrics
            )
            
            if predicted_sql:
                status = "success"
                error_message = None
            else:
                status = "error"
                error_message = "Failed to extract SQL from response"
            
        except TimeoutError as e:
            logger.error(f"Timeout for {sample.sample_id}: {e}")
            predicted_sql = None
            status = "timeout"
            error_message = str(e)
            
        except Exception as e:
            logger.error(f"Error for {sample.sample_id}: {e}")
            predicted_sql = None
            status = "error"
            error_message = str(e)
        
        # Update metrics
        metrics.execution_time_ms = int((time.time() - start_time) * 1000)
        
        return StrategyResult(
            sample_id=sample.sample_id,
            predicted_sql=predicted_sql,
            status=status,
            error_message=error_message,
            metrics=metrics,
            intermediate_outputs=intermediate
        )
    
    @abstractmethod
    def _execute_strategy(
        self,
        sample: Sample,
        llm_client: Any,
        strategy_config: dict[str, Any],
        metrics: StrategyMetrics
    ) -> tuple[str | None, dict[str, Any]]:
        """
        Execute the strategy-specific logic.
        
        Args:
            sample: Sample to process
            llm_client: LLM client
            strategy_config: Strategy configuration
            metrics: Metrics object to update
            
        Returns:
            Tuple of (predicted_sql, intermediate_outputs)
        """
        pass
    
    def _serialize_schema(self, sample: Sample, question: str) -> str:
        """
        Serialize schema for prompt.
        
        Args:
            sample: Sample with schema
            question: Question for relevance calculation
            
        Returns:
            Serialized schema text
        """
        schema = sample.schema
        
        # Check if truncation is needed
        max_tokens = self.config.get("strategies", {}).get("max_schema_tokens", 4000)
        truncation_enabled = self.config.get("strategies", {}).get("schema_truncation_enabled", True)
        
        if truncation_enabled:
            # Serialize and check token count
            full_text = self.schema_serializer.serialize(schema)
            token_count = self.schema_serializer.count_tokens(full_text)
            
            if token_count > max_tokens:
                logger.info(f"Schema exceeds {max_tokens} tokens ({token_count}), truncating...")
                schema = self.schema_serializer.truncate_schema(schema, question, max_tokens)
        
        return self.schema_serializer.serialize(schema)
    
    def _call_llm(
        self,
        llm_client: Any,
        system_prompt: str,
        user_prompt: str,
        metrics: StrategyMetrics
    ) -> str:
        """
        Call LLM and update metrics.
        
        Args:
            llm_client: LLM client
            system_prompt: System prompt
            user_prompt: User prompt
            metrics: Metrics to update
            
        Returns:
            LLM response text
        """
        response = llm_client.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt
        )
        
        # Update metrics
        metrics.api_calls += 1
        if hasattr(response, 'usage'):
            metrics.total_input_tokens += getattr(response.usage, 'prompt_tokens', 0)
            metrics.total_output_tokens += getattr(response.usage, 'completion_tokens', 0)
        
        # Extract text from response
        if hasattr(response, 'content'):
            return response.content
        elif hasattr(response, 'text'):
            return response.text
        else:
            return str(response)

    # ------------------------------------------------------------------
    # Shared tool implementations (used by agent strategies)
    # ------------------------------------------------------------------

    def _tool_execute_sql(self, query: str, db_path: str) -> str:
        """Execute a SQL query and return results or error as string."""
        from ..data_loader.db_connector import DBConnector

        if not query:
            return "Error: empty query"
        try:
            with DBConnector(db_path) as conn:
                rows, columns = conn.execute(query, timeout=10)
            if not rows:
                return "Query executed successfully. Result: (empty)"
            header = " | ".join(columns)
            result_rows = [
                " | ".join(str(v) for v in row) for row in rows[:_MAX_TOOL_ROWS]
            ]
            summary = f"Columns: {header}\n" + "\n".join(result_rows)
            if len(rows) > _MAX_TOOL_ROWS:
                summary += f"\n... ({len(rows) - _MAX_TOOL_ROWS} more rows)"
            return summary
        except Exception as exc:
            return f"Error: {exc}"

    def _tool_inspect_values(
        self, table: str, column: str, value: str, db_path: str
    ) -> str:
        """
        Check whether a value exists in a table column.

        Identifiers are double-quoted; the search value is parameterized to
        prevent SQL injection.
        """
        if not table or not column or not value:
            return "Error: table, column, and value are all required."

        if not _VALID_IDENTIFIER_PATTERN.match(table) or not _VALID_IDENTIFIER_PATTERN.match(column):
            return "Error: table or column name contains invalid characters."

        count_sql = f'SELECT COUNT(*) FROM "{table}" WHERE "{column}" LIKE ?'
        sample_sql = (
            f'SELECT DISTINCT "{column}" FROM "{table}" WHERE "{column}" LIKE ? LIMIT 3'
        )
        pattern = f"%{value}%"

        try:
            with sqlite3.connect(db_path) as con:
                cur = con.execute(count_sql, (pattern,))
                row = cur.fetchone()
                count = row[0] if row else 0
                if count:
                    cur2 = con.execute(sample_sql, (pattern,))
                    samples = [str(r[0]) for r in cur2.fetchall()]
                    return f"Found {count} match(es). Sample values: {samples}"
            return f"No rows found in {table}.{column} matching '{value}'."
        except Exception as exc:
            return f"Error: {exc}"
