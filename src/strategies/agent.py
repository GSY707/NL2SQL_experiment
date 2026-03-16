"""
Agent Strategy

A tool-using agent that iteratively refines its SQL by calling:
  - execute_sql  — runs a query against the database and reports results/errors
  - inspect_values — checks whether a value exists in a given column
  - final_answer — submits the final SQL (terminates the loop)

The agent communicates with the LLM through a multi-turn conversation.
Each turn the LLM either calls a tool (JSON response) or provides the
final answer.  The loop terminates when:
  • the LLM issues a final_answer tool call, or
  • the LLM returns text that looks like a plain SQL query (fallback), or
  • max_steps is reached.
"""

import json
import logging
import re
from typing import Any

from ..data_loader.models import Sample
from ..data_loader.db_connector import DBConnector
from .base import BaseStrategyExecutor
from .models import StrategyMetrics
from .prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)

# Maximum rows returned by execute_sql to keep context manageable
_MAX_ROWS = 5


class AgentStrategy(BaseStrategyExecutor):
    """Tool-using agent strategy for NL2SQL."""

    def get_strategy_name(self) -> str:
        return "agent"

    def _execute_strategy(
        self,
        sample: Sample,
        llm_client: Any,
        strategy_config: dict[str, Any],
        metrics: StrategyMetrics,
    ) -> tuple[str | None, dict[str, Any]]:
        """Execute agent strategy with tool-use loop."""
        max_steps: int = (
            strategy_config.get("agent", {}).get("max_steps")
            or strategy_config.get("strategies", {}).get("agent", {}).get("max_steps", 8)
        )

        schema_text = self._serialize_schema(sample, sample.question)

        system_prompt, initial_user_prompt = PromptBuilder.build_agent_initial_prompt(
            db_id=sample.db_id,
            schema=schema_text,
            question=sample.question,
        )

        # Build conversation history
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": initial_user_prompt},
        ]

        steps: list[dict[str, Any]] = []
        final_sql: str | None = None

        for step in range(max_steps):
            # Call LLM with current conversation
            response_text = self._call_llm_messages(llm_client, messages, metrics)
            messages.append({"role": "assistant", "content": response_text})

            # Try to parse tool call from response
            tool_call = self._parse_tool_call(response_text)

            if tool_call is None:
                # LLM returned free text — check if it looks like SQL
                sql_candidate = self.sql_extractor.extract(response_text)
                if sql_candidate:
                    logger.info(
                        f"Agent fallback: treating free-text response as final SQL "
                        f"(step {step + 1})"
                    )
                    final_sql = sql_candidate
                    steps.append({"step": step + 1, "type": "fallback_sql", "sql": final_sql})
                    break
                # Cannot interpret; add hint and continue
                hint = "Please respond with a JSON tool call or a final_answer."
                messages.append({"role": "user", "content": hint})
                steps.append({"step": step + 1, "type": "unrecognized", "response": response_text})
                continue

            tool_name = tool_call.get("tool", "")
            tool_args = tool_call.get("arguments", {})

            # ── Handle tool: final_answer ─────────────────────────────
            if tool_name == "final_answer":
                final_sql = tool_args.get("sql", "")
                if not final_sql:
                    final_sql = self.sql_extractor.extract(response_text)
                steps.append({"step": step + 1, "type": "final_answer", "sql": final_sql})
                logger.info(f"Agent produced final answer at step {step + 1}")
                break

            # ── Handle tool: execute_sql ──────────────────────────────
            elif tool_name == "execute_sql":
                query = tool_args.get("query", "")
                tool_result = self._tool_execute_sql(query, sample.db_path)
                steps.append({
                    "step": step + 1,
                    "type": "execute_sql",
                    "query": query,
                    "result": tool_result,
                })
                if hasattr(llm_client, 'log_tool_call'):
                    llm_client.log_tool_call(tool_name, tool_args, tool_result)

            # ── Handle tool: inspect_values ───────────────────────────
            elif tool_name == "inspect_values":
                table = tool_args.get("table", "")
                column = tool_args.get("column", "")
                value = tool_args.get("value", "")
                tool_result = self._tool_inspect_values(table, column, value, sample.db_path)
                steps.append({
                    "step": step + 1,
                    "type": "inspect_values",
                    "table": table,
                    "column": column,
                    "value": value,
                    "result": tool_result,
                })
                if hasattr(llm_client, 'log_tool_call'):
                    llm_client.log_tool_call(tool_name, tool_args, tool_result)

            else:
                tool_result = f"Unknown tool '{tool_name}'. Available tools: execute_sql, inspect_values, final_answer."
                steps.append({"step": step + 1, "type": "unknown_tool", "tool": tool_name})

            # Feed tool result back to the LLM
            tool_msg = PromptBuilder.build_agent_tool_result_prompt(tool_name, tool_result)
            messages.append({"role": "user", "content": tool_msg})

        else:
            # Reached max_steps without a final_answer — try last SQL seen in steps
            logger.warning(f"Agent reached max_steps ({max_steps}) without final_answer")
            for s in reversed(steps):
                candidate = s.get("query") or s.get("sql")
                if candidate:
                    sql_candidate = self.sql_extractor.extract(candidate) or candidate
                    if sql_candidate:
                        final_sql = sql_candidate
                        break

        intermediate = {
            "schema_text": schema_text,
            "steps": steps,
            "step_count": len(steps),
        }

        return final_sql, intermediate

    # ------------------------------------------------------------------
    # Tool implementations
    # ------------------------------------------------------------------

    def _tool_execute_sql(self, query: str, db_path: str) -> str:
        """Execute a SQL query and return results or error as string."""
        if not query:
            return "Error: empty query"
        try:
            with DBConnector(db_path) as conn:
                rows, columns = conn.execute(query, timeout=10)
            if not rows:
                return "Query executed successfully. Result: (empty)"
            header = " | ".join(columns)
            result_rows = [" | ".join(str(v) for v in row) for row in rows[:_MAX_ROWS]]
            summary = f"Columns: {header}\n" + "\n".join(result_rows)
            if len(rows) > _MAX_ROWS:
                summary += f"\n... ({len(rows) - _MAX_ROWS} more rows)"
            return summary
        except Exception as exc:
            return f"Error: {exc}"

    def _tool_inspect_values(
        self, table: str, column: str, value: str, db_path: str
    ) -> str:
        """Check whether a value exists in a table column."""
        if not table or not column or not value:
            return "Error: table, column, and value are all required."

        # Validate identifier names to prevent injection via table/column names.
        # SQLite identifiers may contain letters, digits, underscores, or be any
        # non-empty string when double-quoted; we allow the safe subset here.
        import re as _re
        if not _re.match(r"^[A-Za-z_][A-Za-z0-9_ ]*$", table) or not _re.match(
            r"^[A-Za-z_][A-Za-z0-9_ ]*$", column
        ):
            return "Error: table or column name contains invalid characters."

        # Use double-quoting for identifiers and a parameterized placeholder for
        # the value to prevent SQL injection through the search term.
        count_sql = f'SELECT COUNT(*) FROM "{table}" WHERE "{column}" LIKE ?'
        sample_sql = f'SELECT DISTINCT "{column}" FROM "{table}" WHERE "{column}" LIKE ? LIMIT 3'
        pattern = f"%{value}%"

        try:
            import sqlite3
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

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _call_llm_messages(
        self,
        llm_client: Any,
        messages: list[dict[str, str]],
        metrics: StrategyMetrics,
    ) -> str:
        """Call LLM with a full message list and update metrics."""
        response = llm_client.call_chat(messages, temperature=0.0)
        metrics.api_calls += 1
        # Track token usage via last_usage stored by the client
        if hasattr(llm_client, 'last_usage') and llm_client.last_usage:
            metrics.total_input_tokens += llm_client.last_usage.prompt_tokens
            metrics.total_output_tokens += llm_client.last_usage.completion_tokens
        return response if isinstance(response, str) else str(response)

    def _parse_tool_call(self, text: str) -> dict[str, Any] | None:
        """
        Try to parse a JSON tool-call object from LLM response text.

        Returns the parsed dict or None if parsing fails.
        """
        text = text.strip()

        # Attempt 1: entire response is JSON
        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and "tool" in obj:
                return obj
        except json.JSONDecodeError:
            pass

        # Attempt 2: JSON inside a code block
        code_block = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if code_block:
            try:
                obj = json.loads(code_block.group(1))
                if isinstance(obj, dict) and "tool" in obj:
                    return obj
            except json.JSONDecodeError:
                pass

        # Attempt 3: extract outermost {...} using brace counting
        brace_candidate = self._extract_outermost_json(text)
        if brace_candidate:
            try:
                obj = json.loads(brace_candidate)
                if isinstance(obj, dict) and "tool" in obj:
                    return obj
            except json.JSONDecodeError:
                pass

        return None

    @staticmethod
    def _extract_outermost_json(text: str) -> str | None:
        """
        Find the first complete top-level JSON object in *text* by counting
        braces.  Returns the JSON string or None if none is found.
        """
        start = text.find("{")
        if start == -1:
            return None

        depth = 0
        in_string = False
        escape_next = False

        for i, ch in enumerate(text[start:], start):
            if escape_next:
                escape_next = False
                continue
            if ch == "\\" and in_string:
                escape_next = True
                continue
            if ch == '"':
                in_string = not in_string
                continue
            if in_string:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return text[start : i + 1]

        return None
