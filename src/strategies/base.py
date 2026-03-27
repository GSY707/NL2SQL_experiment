"""
Base Strategy Executor

Abstract base class for all strategy executors.
"""

import json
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

    def debug_reflect_on_error(
        self,
        sample: Sample,
        llm_client: Any,
        strategy_config: dict[str, Any],
        predicted_sql: str,
        evaluation_error: str | None = None,
    ) -> dict[str, Any] | None:
        """Default post-hoc reflection path for non-agent strategies."""
        reflection_cfg = strategy_config.get("strategies", {}).get(self.get_strategy_name(), {})
        if not reflection_cfg.get("enable_debug_reflection", False):
            return None

        from .agent import AgentStrategy

        reflection_agent = AgentStrategy(self.config)
        return reflection_agent.debug_reflect_on_error(
            sample=sample,
            llm_client=llm_client,
            strategy_config=strategy_config,
            predicted_sql=predicted_sql,
            evaluation_error=evaluation_error,
            reflection_config_key=self.get_strategy_name(),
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

    def _serialize_table_map(self, sample: Sample) -> str:
        """Serialize only table names and foreign keys for agent-style discovery."""
        lines = ["Tables:"]
        for table in sample.schema.tables:
            lines.append(f"- {table.table_name}")

        lines.append("")
        lines.append("Foreign Keys:")
        if sample.schema.foreign_keys:
            for table1, column1, table2, column2 in sample.schema.foreign_keys:
                lines.append(f"- {table1}.{column1} -> {table2}.{column2}")
        else:
            lines.append("- (none)")

        return "\n".join(lines)
    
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
            metrics.total_thinking_tokens += getattr(response.usage, 'thinking_tokens', 0)
        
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
        """Execute a SQL query and return structured JSON results."""
        from ..data_loader.db_connector import DBConnector

        if not query:
            return json.dumps(
                {
                    "status": "error",
                    "error_message": "empty query",
                    "columns": [],
                    "rows": [],
                },
                ensure_ascii=False,
            )
        try:
            with DBConnector(db_path) as conn:
                rows, columns = conn.execute(query, timeout=10)
            preview_rows = [list(row) for row in rows[:_MAX_TOOL_ROWS]]
            return json.dumps(
                {
                    "status": "success",
                    "error_message": None,
                    "columns": list(columns),
                    "rows": preview_rows,
                    "row_count": len(rows),
                    "truncated": len(rows) > _MAX_TOOL_ROWS,
                    "result_shape": self._build_result_shape_summary(columns, rows, preview_rows),
                    "duplicate_summary": self._build_duplicate_summary(columns, preview_rows),
                    "hints": self._build_result_hints(columns, rows, preview_rows),
                },
                ensure_ascii=False,
            )
        except Exception as exc:
            return json.dumps(
                {
                    "status": "error",
                    "error_message": str(exc),
                    "columns": [],
                    "rows": [],
                    "result_shape": None,
                    "duplicate_summary": None,
                    "hints": [],
                },
                ensure_ascii=False,
            )

    @staticmethod
    def _build_result_shape_summary(columns: list[str], rows: list[tuple], preview_rows: list[list[Any]]) -> dict[str, Any]:
        """Summarize the high-level shape of a SQL result to guide validation."""
        row_count = len(rows)
        column_count = len(columns)
        looks_empty = row_count == 0
        looks_scalar = row_count == 1 and column_count == 1
        if looks_empty:
            shape_label = "empty"
        elif looks_scalar:
            shape_label = "scalar"
        elif row_count == 1:
            shape_label = "single_row"
        elif column_count == 1:
            shape_label = "single_column_list"
        else:
            shape_label = "table"

        return {
            "shape_label": shape_label,
            "row_count": row_count,
            "column_count": column_count,
            "preview_row_count": len(preview_rows),
            "returns_single_row": row_count == 1,
            "returns_single_column": column_count == 1,
            "looks_scalar": looks_scalar,
            "looks_empty": looks_empty,
        }

    @staticmethod
    def _build_duplicate_summary(columns: list[str], preview_rows: list[list[Any]]) -> dict[str, Any]:
        """Compute lightweight duplicate signals from preview rows."""
        row_tuples = [tuple(row) for row in preview_rows]
        preview_row_duplicate_count = len(row_tuples) - len(set(row_tuples))

        first_column_values: list[Any] = []
        if columns:
            first_column_values = [row[0] for row in preview_rows if row]
        preview_first_column_duplicate_count = len(first_column_values) - len(set(first_column_values))

        possible_join_expansion = (
            len(preview_rows) > 1 and (
                preview_row_duplicate_count > 0
                or (len(columns) > 1 and preview_first_column_duplicate_count > 0)
            )
        )

        return {
            "preview_row_duplicate_count": preview_row_duplicate_count,
            "preview_first_column_duplicate_count": preview_first_column_duplicate_count,
            "preview_first_column_unique_count": len(set(first_column_values)),
            "possible_join_expansion": possible_join_expansion,
        }

    @staticmethod
    def _build_result_hints(columns: list[str], rows: list[tuple], preview_rows: list[list[Any]]) -> list[str]:
        """Generate compact semantic hints to help the model validate a candidate SQL."""
        hints: list[str] = []
        row_count = len(rows)
        column_count = len(columns)

        if row_count == 0:
            hints.append("Result is empty; check filters, join direction, or literal values.")
            return hints

        if row_count == 1 and column_count == 1:
            hints.append("Result looks like a scalar answer.")
        elif row_count > 1 and column_count == 1:
            hints.append("Result looks like a list of values rather than a scalar answer.")
        elif row_count == 1 and column_count > 1:
            hints.append("Result is a single row with multiple columns; verify the requested projection shape.")
        else:
            hints.append("Result is a multi-row, multi-column table; verify DISTINCT, joins, and projection shape.")

        duplicate_summary = BaseStrategyExecutor._build_duplicate_summary(columns, preview_rows)
        if duplicate_summary["possible_join_expansion"]:
            hints.append("Preview contains repeated keys or duplicate rows; check JOIN conditions or DISTINCT.")

        if row_count > _MAX_TOOL_ROWS:
            hints.append("Preview is truncated; validate the top rows and row count before finalizing.")

        return hints

    def _tool_get_schema(self, tables: list[str], sample: Sample) -> str:
        """Return structured schema information for the requested tables."""
        if not tables:
            return json.dumps(
                {
                    "status": "error",
                    "tables_info": {},
                    "error": "tables must be a non-empty list",
                },
                ensure_ascii=False,
            )

        table_lookup = {table.table_name: table for table in sample.schema.tables}
        tables_info: dict[str, str] = {}
        missing_tables: list[str] = []

        for table_name in tables:
            table = table_lookup.get(table_name)
            if table is None:
                missing_tables.append(table_name)
                continue

            lines = [f"CREATE TABLE {table.table_name} ("]
            column_lines = []
            for column in table.columns:
                column_def = f"  {column.column_name} {column.column_type.upper()}"
                if column.is_primary_key:
                    column_def += " PRIMARY KEY"
                column_lines.append(column_def)

            for table1, column1, table2, column2 in sample.schema.foreign_keys:
                if table1 == table.table_name:
                    column_lines.append(
                        f"  FOREIGN KEY ({column1}) REFERENCES {table2}({column2})"
                    )

            lines.append(",\n".join(column_lines))
            lines.append(");")
            tables_info[table_name] = "\n".join(lines)

        error = None
        status = "success"
        if missing_tables:
            status = "error" if not tables_info else "success"
            error = f"Unknown tables: {missing_tables}"

        return json.dumps(
            {
                "status": status,
                "tables_info": tables_info,
                "error": error,
            },
            ensure_ascii=False,
        )

    def _tool_profile_column(
        self,
        table_name: str,
        column_name: str,
        db_path: str,
        sample: Sample,
    ) -> str:
        """Profile a specific column and return structured JSON distribution info."""
        if not table_name or not column_name:
            return json.dumps(
                {
                    "status": "error",
                    "error": "table_name and column_name are required",
                },
                ensure_ascii=False,
            )

        if not _VALID_IDENTIFIER_PATTERN.match(table_name) or not _VALID_IDENTIFIER_PATTERN.match(column_name):
            return json.dumps(
                {
                    "status": "error",
                    "error": "table_name or column_name contains invalid characters",
                },
                ensure_ascii=False,
            )

        table = next((table for table in sample.schema.tables if table.table_name == table_name), None)
        if table is None:
            return json.dumps(
                {
                    "status": "error",
                    "error": f"Unknown table: {table_name}",
                },
                ensure_ascii=False,
            )

        column = next((column for column in table.columns if column.column_name == column_name), None)
        if column is None:
            return json.dumps(
                {
                    "status": "error",
                    "error": f"Unknown column: {table_name}.{column_name}",
                },
                ensure_ascii=False,
            )

        quoted_table = f'"{table_name}"'
        quoted_column = f'"{column_name}"'
        total_rows_sql = f"SELECT COUNT(*) FROM {quoted_table}"
        distinct_sql = f"SELECT COUNT(DISTINCT {quoted_column}) FROM {quoted_table}"
        top_values_sql = (
            f"SELECT {quoted_column}, COUNT(*) AS freq FROM {quoted_table} "
            f"GROUP BY {quoted_column} ORDER BY freq DESC, {quoted_column} LIMIT 5"
        )
        min_max_sql = f"SELECT MIN({quoted_column}), MAX({quoted_column}) FROM {quoted_table}"

        try:
            with sqlite3.connect(db_path) as con:
                total_rows = con.execute(total_rows_sql).fetchone()[0]
                distinct_values = con.execute(distinct_sql).fetchone()[0]

                top_values: list[str] = []
                min_max = None
                column_type = column.column_type.upper()

                if column.column_type.lower() in {"text", "time", "boolean", "others"}:
                    for value, count in con.execute(top_values_sql).fetchall():
                        rendered = "NULL" if value is None else str(value)
                        top_values.append(f"{rendered} (Count: {count})")
                else:
                    row = con.execute(min_max_sql).fetchone()
                    min_max = list(row) if row else None

            return json.dumps(
                {
                    "status": "success",
                    "data_type": column_type,
                    "total_rows": total_rows,
                    "distinct_values": distinct_values,
                    "top_values": top_values,
                    "min_max": min_max,
                },
                ensure_ascii=False,
            )
        except Exception as exc:
            return json.dumps(
                {
                    "status": "error",
                    "error": str(exc),
                },
                ensure_ascii=False,
            )

