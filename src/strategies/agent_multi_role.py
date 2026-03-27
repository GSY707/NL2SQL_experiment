"""
Multi-Role Agent Strategy (`agent_multi_role`)

Implements the 3-role pipeline described in the project definition:

  Role 1 — Selector:
    Analyses the question and picks the relevant tables/columns from the
    full schema.  Does NOT generate SQL.

  Role 2 — Decomposer:
    Takes the selected schema and produces a step-by-step Intermediate
    Representation (IR) / plan for the SQL query.  Uses DeepSeek's thinking
    mode for CoT when available.  Does NOT write SQL.

  Role 3 — Refiner:
    Translates the Decomposer's plan into actual SQL, validates it with tools
    (inspect_values, execute_sql), and iteratively corrects any errors.

This strategy uses the same JSON-based tool-call protocol as AgentStrategy.
"""

import json
import logging
import re
from typing import Any

from ..data_loader.models import Sample, SchemaInfo
from .base import BaseStrategyExecutor
from .models import StrategyMetrics
from .prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)


class MultiRoleAgentStrategy(BaseStrategyExecutor):
    """Three-role agent strategy: Selector → Decomposer → Refiner."""

    def get_strategy_name(self) -> str:
        return "agent_multi_role"

    def _execute_strategy(
        self,
        sample: Sample,
        llm_client: Any,
        strategy_config: dict[str, Any],
        metrics: StrategyMetrics,
    ) -> tuple[str | None, dict[str, Any]]:
        """Execute multi-role agent pipeline."""
        max_refiner_steps: int = (
            strategy_config.get("agent_multi_role", {}).get("max_refiner_steps")
            or strategy_config.get("strategies", {}).get(
                "agent_multi_role", {}
            ).get("max_refiner_steps", 8)
        )

        schema_text = self._serialize_schema(sample, sample.question)
        table_list = self._build_table_list(sample)

        # ── Role 1: Selector ──────────────────────────────────────────
        selected_schema, selector_response = self._run_selector(
            sample=sample,
            schema_text=schema_text,
            table_list=table_list,
            llm_client=llm_client,
            metrics=metrics,
        )

        # ── Role 2: Decomposer ────────────────────────────────────────
        plan, decomposer_response = self._run_decomposer(
            sample=sample,
            selected_schema=selected_schema,
            llm_client=llm_client,
            metrics=metrics,
        )

        # ── Role 3: Refiner ───────────────────────────────────────────
        final_sql, refiner_steps = self._run_refiner(
            sample=sample,
            selected_schema=selected_schema,
            plan=plan,
            llm_client=llm_client,
            metrics=metrics,
            max_steps=max_refiner_steps,
        )

        intermediate = {
            "schema_text": schema_text,
            "selected_schema": selected_schema,
            "selector_response": selector_response,
            "plan": plan,
            "decomposer_response": decomposer_response,
            "refiner_steps": refiner_steps,
        }

        return final_sql, intermediate

    # ------------------------------------------------------------------
    # Role implementations
    # ------------------------------------------------------------------

    def _run_selector(
        self,
        sample: Sample,
        schema_text: str,
        table_list: str,
        llm_client: Any,
        metrics: StrategyMetrics,
    ) -> tuple[str, str]:
        """
        Role 1: Selector — identify relevant tables and columns.

        Returns (selected_schema_text, raw_response).
        Falls back to full schema if parsing fails.
        """
        system_prompt, user_prompt = PromptBuilder.build_multi_role_selector_prompt(
            db_id=sample.db_id,
            question=sample.question,
            table_list=table_list,
        )
        response = self._call_llm(llm_client, system_prompt, user_prompt, metrics)

        # Parse "Selected Tables" from response and filter schema
        selected_schema = self._parse_selector_output(response, sample)
        return selected_schema, response

    def _run_decomposer(
        self,
        sample: Sample,
        selected_schema: str,
        llm_client: Any,
        metrics: StrategyMetrics,
    ) -> tuple[str, str]:
        """
        Role 2: Decomposer — produce a step-by-step plan.

        Returns (plan_text, raw_response).
        Falls back to raw response if parsing fails.
        """
        system_prompt, user_prompt = PromptBuilder.build_multi_role_decomposer_prompt(
            question=sample.question,
            selected_schema=selected_schema,
        )
        response = self._call_llm(llm_client, system_prompt, user_prompt, metrics)
        return response.strip(), response

    def _run_refiner(
        self,
        sample: Sample,
        selected_schema: str,
        plan: str,
        llm_client: Any,
        metrics: StrategyMetrics,
        max_steps: int,
    ) -> tuple[str | None, list[dict[str, Any]]]:
        """
        Role 3: Refiner — generate, verify, and correct SQL.

        Returns (final_sql, steps_list).
        """
        system_prompt, initial_user_prompt = (
            PromptBuilder.build_multi_role_refiner_initial_prompt(
                question=sample.question,
                selected_schema=selected_schema,
                plan=plan,
            )
        )

        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": initial_user_prompt},
        ]

        steps: list[dict[str, Any]] = []
        final_sql: str | None = None

        for step in range(max_steps):
            response_text = self._call_llm_messages(llm_client, messages, metrics)
            messages.append({"role": "assistant", "content": response_text})

            tool_call = self._parse_tool_call(response_text)

            if tool_call is None:
                sql_candidate = self.sql_extractor.extract(response_text)
                if sql_candidate:
                    final_sql = sql_candidate
                    steps.append(
                        {"step": step + 1, "type": "fallback_sql", "sql": final_sql}
                    )
                    break
                hint = "Please respond with a JSON tool call or a final_answer."
                messages.append({"role": "user", "content": hint})
                steps.append(
                    {"step": step + 1, "type": "unrecognized", "response": response_text}
                )
                continue

            tool_name = tool_call.get("tool", "")
            tool_args = tool_call.get("arguments", {})

            if tool_name == "final_answer":
                final_sql = tool_args.get("sql", "")
                if not final_sql:
                    final_sql = self.sql_extractor.extract(response_text)
                steps.append(
                    {"step": step + 1, "type": "final_answer", "sql": final_sql}
                )
                logger.info(f"MultiRoleAgent Refiner produced final answer at step {step + 1}")
                break

            elif tool_name == "execute_sql":
                query = tool_args.get("query", "")
                tool_result = self._tool_execute_sql(query, sample.db_path)
                steps.append(
                    {
                        "step": step + 1,
                        "type": "execute_sql",
                        "query": query,
                        "result": tool_result,
                    }
                )

            elif tool_name == "inspect_values":
                table = tool_args.get("table", "")
                column = tool_args.get("column", "")
                value = tool_args.get("value", "")
                tool_result = self._tool_inspect_values(
                    table, column, value, sample.db_path
                )
                steps.append(
                    {
                        "step": step + 1,
                        "type": "inspect_values",
                        "table": table,
                        "column": column,
                        "value": value,
                        "result": tool_result,
                    }
                )

            else:
                tool_result = (
                    f"Unknown tool '{tool_name}'. "
                    "Available tools: execute_sql, inspect_values, final_answer."
                )
                steps.append(
                    {"step": step + 1, "type": "unknown_tool", "tool": tool_name}
                )

            tool_msg = PromptBuilder.build_agent_tool_result_prompt(tool_name, tool_result)
            messages.append({"role": "user", "content": tool_msg})

        else:
            logger.warning(
                f"MultiRoleAgent Refiner reached max_steps ({max_steps}) without final_answer"
            )
            for s in reversed(steps):
                candidate = s.get("query") or s.get("sql")
                if candidate:
                    sql_candidate = self.sql_extractor.extract(candidate) or candidate
                    if sql_candidate:
                        final_sql = sql_candidate
                        break

        return final_sql, steps

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_table_list(self, sample: Sample) -> str:
        """Produce a compact table+column listing from the sample schema."""
        lines = []
        for t in sample.schema.tables:
            pk_cols = {c.column_name for c in t.columns if c.is_primary_key}
            col_parts = []
            for c in t.columns:
                name = c.column_name
                if c.is_primary_key:
                    name += "*"
                col_parts.append(name)
            lines.append(f"- {t.table_name} ({', '.join(col_parts)})")
        if sample.schema.foreign_keys:
            fk_parts = [
                f"{fk[0]}.{fk[1]}→{fk[2]}.{fk[3]}"
                for fk in sample.schema.foreign_keys
            ]
            lines.append(f"FK: {'; '.join(fk_parts)}")
        return "\n".join(lines)

    def _parse_selector_output(self, response: str, sample: Sample) -> str:
        """
        Parse the Selector's output to build a reduced schema description.

        Looks for 'Selected Tables:' lines and filters the schema to only
        include those tables.  Falls back to the full schema if parsing fails.
        """
        tables_match = re.search(
            r"Selected Tables:\s*\[([^\]]*)\]", response, re.IGNORECASE
        )

        if not tables_match:
            return self._serialize_schema(sample, sample.question)

        selected_names = {
            t.strip().strip("'\"").lower()
            for t in tables_match.group(1).split(",")
            if t.strip()
        }

        if not selected_names:
            return self._serialize_schema(sample, sample.question)

        # Filter tables to only selected ones
        filtered_tables = [
            t for t in sample.schema.tables
            if t.table_name.lower() in selected_names
        ]

        if not filtered_tables:
            return self._serialize_schema(sample, sample.question)

        # Filter foreign keys to only those between selected tables
        filtered_fks = [
            fk for fk in sample.schema.foreign_keys
            if fk[0].lower() in selected_names and fk[2].lower() in selected_names
        ]

        filtered_schema = SchemaInfo(
            db_id=sample.schema.db_id,
            tables=filtered_tables,
            foreign_keys=filtered_fks,
        )
        return self.schema_serializer.serialize(filtered_schema)

    def _call_llm_messages(
        self,
        llm_client: Any,
        messages: list[dict[str, str]],
        metrics: StrategyMetrics,
    ) -> str:
        """Call LLM with a full message list and update metrics."""
        response = llm_client.call_chat(messages, temperature=0.0)
        metrics.api_calls += 1
        if hasattr(llm_client, "last_usage") and llm_client.last_usage:
            metrics.total_input_tokens += llm_client.last_usage.prompt_tokens
            metrics.total_output_tokens += llm_client.last_usage.completion_tokens
            metrics.total_thinking_tokens += getattr(llm_client.last_usage, 'thinking_tokens', 0)
        return response if isinstance(response, str) else str(response)

    def _parse_tool_call(self, text: str) -> dict[str, Any] | None:
        """
        Try to parse a JSON tool-call object from LLM response text.

        Returns the parsed dict or None if parsing fails.
        """
        text = text.strip()

        try:
            obj = json.loads(text)
            if isinstance(obj, dict) and "tool" in obj:
                return obj
        except json.JSONDecodeError:
            pass

        code_block = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
        if code_block:
            try:
                obj = json.loads(code_block.group(1))
                if isinstance(obj, dict) and "tool" in obj:
                    return obj
            except json.JSONDecodeError:
                pass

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
        """Find the first complete top-level JSON object in text."""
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
