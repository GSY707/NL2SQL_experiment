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
from .base import BaseStrategyExecutor
from .models import StrategyMetrics
from .prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)


class AgentStrategy(BaseStrategyExecutor):
    """Tool-using agent strategy for NL2SQL."""

    _DEFAULT_TOOL_RESULT_MAX_CHARS = 480

    def get_strategy_name(self) -> str:
        return "agent_heuristic"

    def _execute_strategy(
        self,
        sample: Sample,
        llm_client: Any,
        strategy_config: dict[str, Any],
        metrics: StrategyMetrics,
    ) -> tuple[str | None, dict[str, Any]]:
        """Execute agent strategy with tool-use loop."""
        agent_cfg: dict[str, Any] = strategy_config.get("strategies", {}).get("agent_heuristic", {})
        max_steps: int = (
            strategy_config.get("agent", {}).get("max_steps")
            or agent_cfg.get("max_steps")
            or strategy_config.get("strategies", {}).get("agent", {}).get("max_steps", 8)
        )
        tool_result_max_chars = int(agent_cfg.get("tool_result_max_chars", 480))
        canonical_tool_echo = bool(agent_cfg.get("canonical_tool_echo", True))

        schema_text = self._serialize_table_map(sample)

        system_prompt, initial_user_prompt = PromptBuilder.build_agent_initial_prompt(
            db_id=sample.db_id,
            schema=schema_text,
            question=sample.question,
        )

        final_sql, loop_state = self._run_tool_loop(
            sample=sample,
            llm_client=llm_client,
            metrics=metrics,
            system_prompt=system_prompt,
            initial_user_prompt=initial_user_prompt,
            max_steps=max_steps,
            tool_result_max_chars=tool_result_max_chars,
            canonical_tool_echo=canonical_tool_echo,
            terminal_tool_name="final_answer",
            terminal_argument_name="sql",
            unrecognized_hint="Return exactly one JSON object: get_schema, profile_column, execute_sql, or final_answer.",
            auto_validate_terminal_sql=True,
        )

        intermediate = {
            "schema_text": schema_text,
            "steps": loop_state["steps"],
            "step_count": len(loop_state["steps"]),
        }

        return final_sql, intermediate

    def debug_reflect_on_error(
        self,
        sample: Sample,
        llm_client: Any,
        strategy_config: dict[str, Any],
        predicted_sql: str,
        evaluation_error: str | None = None,
        reflection_config_key: str | None = None,
    ) -> dict[str, Any] | None:
        """Ask the model to analyze a wrong answer using the same tool loop."""
        config_key = reflection_config_key or "agent_heuristic"
        agent_cfg: dict[str, Any] = strategy_config.get("strategies", {}).get(config_key, {})
        if not agent_cfg.get("enable_debug_reflection", True):
            return None

        if not predicted_sql or not sample.gold_sql:
            return None

        reflection_metrics = StrategyMetrics()
        schema_text = self._serialize_table_map(sample)
        max_steps = int(agent_cfg.get("debug_reflection_max_steps", 6))
        tool_result_max_chars = int(agent_cfg.get("tool_result_max_chars", self._DEFAULT_TOOL_RESULT_MAX_CHARS))
        canonical_tool_echo = bool(agent_cfg.get("canonical_tool_echo", True))

        system_prompt, initial_user_prompt = PromptBuilder.build_agent_reflection_prompt(
            db_id=sample.db_id,
            schema=schema_text,
            question=sample.question,
            predicted_sql=predicted_sql,
            gold_sql=sample.gold_sql,
            evaluation_error=evaluation_error,
        )

        explanation, loop_state = self._run_tool_loop(
            sample=sample,
            llm_client=llm_client,
            metrics=reflection_metrics,
            system_prompt=system_prompt,
            initial_user_prompt=initial_user_prompt,
            max_steps=max_steps,
            tool_result_max_chars=tool_result_max_chars,
            canonical_tool_echo=canonical_tool_echo,
            terminal_tool_name="final_reflection",
            terminal_argument_name="explanation",
            unrecognized_hint="Return exactly one JSON object: get_schema, profile_column, execute_sql, or final_reflection.",
            auto_validate_terminal_sql=False,
        )

        return {
            "schema_text": schema_text,
            "steps": loop_state["steps"],
            "step_count": len(loop_state["steps"]),
            "explanation": explanation,
            "metrics": {
                "total_input_tokens": reflection_metrics.total_input_tokens,
                "total_output_tokens": reflection_metrics.total_output_tokens,
                "total_thinking_tokens": reflection_metrics.total_thinking_tokens,
                "api_calls": reflection_metrics.api_calls,
                "execution_time_ms": reflection_metrics.execution_time_ms,
            },
        }

    def _run_tool_loop(
        self,
        sample: Sample,
        llm_client: Any,
        metrics: StrategyMetrics,
        system_prompt: str,
        initial_user_prompt: str,
        max_steps: int,
        tool_result_max_chars: int,
        canonical_tool_echo: bool,
        terminal_tool_name: str,
        terminal_argument_name: str,
        unrecognized_hint: str,
        auto_validate_terminal_sql: bool,
    ) -> tuple[str | None, dict[str, Any]]:
        """Shared tool-use loop for both answer generation and debug reflection."""
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": initial_user_prompt},
        ]
        steps: list[dict[str, Any]] = []
        terminal_value: str | None = None
        successfully_validated_sql: set[str] = set()
        self_checked_terminal_values: set[str] = set()
        last_free_text_response: str | None = None

        for step in range(max_steps):
            response_text = self._call_llm_messages(llm_client, messages, metrics)
            tool_calls = self._parse_tool_calls(response_text)
            tool_call = tool_calls[0] if tool_calls else None

            if tool_call is not None and canonical_tool_echo:
                assistant_msg = self._canonicalize_tool_calls(tool_calls)
            else:
                assistant_msg = response_text
            messages.append({"role": "assistant", "content": assistant_msg})

            if tool_call is None:
                if terminal_tool_name == "final_answer":
                    sql_candidate = self.sql_extractor.extract(response_text)
                    if sql_candidate:
                        logger.info(
                            f"Agent fallback: treating free-text response as final SQL (step {step + 1})"
                        )
                        terminal_value = sql_candidate
                        steps.append({"step": step + 1, "type": "fallback_sql", "sql": terminal_value})
                        break
                if response_text.strip():
                    last_free_text_response = response_text.strip()
                messages.append({"role": "user", "content": unrecognized_hint})
                steps.append({"step": step + 1, "type": "unrecognized", "response": response_text})
                continue

            for tool_index, current_tool_call in enumerate(tool_calls, start=1):
                tool_name = current_tool_call.get("tool", "")
                tool_args = current_tool_call.get("arguments", {})
                action_step = len(steps) + 1

                if tool_name == terminal_tool_name:
                    candidate_value = tool_args.get(terminal_argument_name, "")
                    if terminal_tool_name == "final_answer" and not candidate_value:
                        candidate_value = self.sql_extractor.extract(response_text)

                    normalized_candidate = self._normalize_sql(candidate_value)

                    if auto_validate_terminal_sql:
                        if candidate_value and normalized_candidate not in successfully_validated_sql:
                            tool_result = self._tool_execute_sql(candidate_value, sample.db_path)
                            if self._is_successful_tool_result(tool_result):
                                successfully_validated_sql.add(normalized_candidate)
                            steps.append({
                                "step": action_step,
                                "type": "execute_sql",
                                "query": candidate_value,
                                "result": tool_result,
                                "auto_validation": True,
                                "from_final_answer": True,
                            })
                            if hasattr(llm_client, 'log_tool_call'):
                                llm_client.log_tool_call("execute_sql", {"query": candidate_value}, tool_result)

                            extra_instruction = (
                                "You attempted final_answer before validating the same SQL. "
                                "The candidate SQL was executed automatically. "
                                "If it is correct, repeat that exact SQL via final_answer. Otherwise fix it."
                            )
                            tool_result_for_llm = self._truncate_for_llm(tool_result, tool_result_max_chars)
                            tool_msg = PromptBuilder.build_agent_tool_result_prompt(
                                "execute_sql",
                                tool_result_for_llm,
                                extra_instruction=extra_instruction,
                                terminal_tool_name=terminal_tool_name,
                            )
                            messages.append({"role": "user", "content": tool_msg})
                            break

                        if candidate_value and normalized_candidate not in self_checked_terminal_values:
                            self_checked_terminal_values.add(normalized_candidate)
                            steps.append({
                                "step": action_step,
                                "type": "pre_final_check",
                                "sql": candidate_value,
                            })
                            messages.append({
                                "role": "user",
                                "content": PromptBuilder.build_agent_pre_final_check_prompt(candidate_value),
                            })
                            break

                    terminal_value = candidate_value
                    step_payload = {"step": action_step, "type": terminal_tool_name}
                    step_payload[terminal_argument_name] = terminal_value
                    if terminal_tool_name == "final_answer":
                        step_payload["validated"] = bool(candidate_value)
                    steps.append(step_payload)
                    logger.info(f"Agent produced {terminal_tool_name} at step {action_step}")
                    break

                if tool_name == "get_schema":
                    tables = tool_args.get("tables", [])
                    if not isinstance(tables, list):
                        tables = []
                    tables = [str(table) for table in tables]
                    tool_result = self._tool_get_schema(tables, sample)
                    steps.append({
                        "step": action_step,
                        "type": "get_schema",
                        "tables": tables,
                        "result": tool_result,
                    })
                    if hasattr(llm_client, 'log_tool_call'):
                        llm_client.log_tool_call(tool_name, tool_args, tool_result)

                elif tool_name == "profile_column":
                    table_name = tool_args.get("table_name", "")
                    column_name = tool_args.get("column_name", "")
                    tool_result = self._tool_profile_column(table_name, column_name, sample.db_path, sample)
                    steps.append({
                        "step": action_step,
                        "type": "profile_column",
                        "table_name": table_name,
                        "column_name": column_name,
                        "result": tool_result,
                    })
                    if hasattr(llm_client, 'log_tool_call'):
                        llm_client.log_tool_call(tool_name, tool_args, tool_result)

                elif tool_name == "execute_sql":
                    query = tool_args.get("query", "")
                    tool_result = self._tool_execute_sql(query, sample.db_path)
                    normalized_query = self._normalize_sql(query)
                    if normalized_query and self._is_successful_tool_result(tool_result):
                        successfully_validated_sql.add(normalized_query)
                    steps.append({
                        "step": action_step,
                        "type": "execute_sql",
                        "query": query,
                        "result": tool_result,
                    })
                    if hasattr(llm_client, 'log_tool_call'):
                        llm_client.log_tool_call(tool_name, tool_args, tool_result)

                else:
                    tool_result = (
                        f"Unknown tool '{tool_name}'. Available tools: get_schema, profile_column, execute_sql, {terminal_tool_name}."
                    )
                    steps.append({"step": action_step, "type": "unknown_tool", "tool": tool_name})

                tool_result_for_llm = self._truncate_for_llm(tool_result, tool_result_max_chars)
                remaining_actions = len(tool_calls) - tool_index
                extra_instruction = None
                if remaining_actions > 0:
                    extra_instruction = (
                        f"You also provided {remaining_actions} additional JSON action(s) in the same response. "
                        "They were executed sequentially. Use the tool results above to decide your next single JSON action."
                    )
                tool_msg = PromptBuilder.build_agent_tool_result_prompt(
                    tool_name,
                    tool_result_for_llm,
                    extra_instruction=extra_instruction,
                    terminal_tool_name=terminal_tool_name,
                )
                messages.append({"role": "user", "content": tool_msg})

            if terminal_value:
                break

        else:
            logger.warning(f"Agent reached max_steps ({max_steps}) without {terminal_tool_name}")
            if terminal_tool_name == "final_answer":
                for step_payload in reversed(steps):
                    candidate = step_payload.get("query") or step_payload.get("sql")
                    if candidate:
                        sql_candidate = self.sql_extractor.extract(candidate) or candidate
                        if sql_candidate:
                            terminal_value = sql_candidate
                            break
            elif terminal_tool_name == "final_reflection":
                terminal_value = self._force_terminal_completion(
                    llm_client=llm_client,
                    messages=messages,
                    metrics=metrics,
                    steps=steps,
                    terminal_tool_name=terminal_tool_name,
                    terminal_argument_name=terminal_argument_name,
                    last_free_text_response=last_free_text_response,
                )

        return terminal_value, {"messages": messages, "steps": steps}

    def _force_terminal_completion(
        self,
        llm_client: Any,
        messages: list[dict[str, str]],
        metrics: StrategyMetrics,
        steps: list[dict[str, Any]],
        terminal_tool_name: str,
        terminal_argument_name: str,
        last_free_text_response: str | None = None,
    ) -> str | None:
        """Ask for one final terminal response after the normal loop is exhausted."""
        forced_prompt = PromptBuilder.build_agent_force_terminal_prompt(
            terminal_tool_name=terminal_tool_name,
            terminal_argument_name=terminal_argument_name,
        )
        terminal_value, response_text = self._request_forced_terminal_response(
            llm_client=llm_client,
            messages=messages,
            metrics=metrics,
            terminal_tool_name=terminal_tool_name,
            terminal_argument_name=terminal_argument_name,
            forced_prompt=forced_prompt,
            steps=steps,
        )
        if terminal_value is not None:
            return terminal_value

        fallback_text = self._extract_plain_forced_closeout_text(response_text)
        if not fallback_text:
            fallback_text = self._extract_plain_forced_closeout_text(last_free_text_response)
        if fallback_text:
            step_payload = {
                "step": len(steps) + 1,
                "type": f"{terminal_tool_name}_fallback_text",
                terminal_argument_name: fallback_text,
                "forced_closeout": True,
            }
            steps.append(step_payload)
            logger.info("Agent produced free-text %s fallback during forced closeout", terminal_tool_name)
            return fallback_text

        return None

    def _request_forced_terminal_response(
        self,
        llm_client: Any,
        messages: list[dict[str, str]],
        metrics: StrategyMetrics,
        terminal_tool_name: str,
        terminal_argument_name: str,
        forced_prompt: str,
        steps: list[dict[str, Any]],
    ) -> tuple[str | None, str]:
        """Request a terminal response and give one corrective retry if the model still calls tools."""
        messages.append({"role": "user", "content": forced_prompt})
        response_text = self._call_llm_messages(llm_client, messages, metrics)
        terminal_value = self._extract_forced_terminal_value(
            response_text=response_text,
            terminal_tool_name=terminal_tool_name,
            terminal_argument_name=terminal_argument_name,
            steps=steps,
        )
        if terminal_value is not None:
            return terminal_value, response_text

        tool_calls = self._parse_tool_calls(response_text)
        if tool_calls:
            messages.append({"role": "assistant", "content": self._canonicalize_tool_calls(tool_calls)})
            retry_prompt = (
                f"Your previous reply was invalid because it called tool(s) instead of returning {terminal_tool_name}. "
                + forced_prompt
            )
            messages.append({"role": "user", "content": retry_prompt})
            retry_text = self._call_llm_messages(llm_client, messages, metrics)
            retry_value = self._extract_forced_terminal_value(
                response_text=retry_text,
                terminal_tool_name=terminal_tool_name,
                terminal_argument_name=terminal_argument_name,
                steps=steps,
            )
            if retry_value is not None:
                return retry_value, retry_text
            if self._parse_tool_calls(retry_text):
                steps.append({
                    "step": len(steps) + 1,
                    "type": f"{terminal_tool_name}_forced_invalid_tool_call",
                    "forced_closeout": True,
                    "response": retry_text,
                })
            return None, retry_text

        return None, response_text

    def _extract_forced_terminal_value(
        self,
        response_text: str,
        terminal_tool_name: str,
        terminal_argument_name: str,
        steps: list[dict[str, Any]],
    ) -> str | None:
        """Extract a terminal tool result from forced-closeout text if present."""
        for tool_call in self._parse_tool_calls(response_text):
            if tool_call.get("tool") != terminal_tool_name:
                continue
            terminal_value = tool_call.get("arguments", {}).get(terminal_argument_name, "")
            step_payload = {"step": len(steps) + 1, "type": terminal_tool_name, "forced_closeout": True}
            step_payload[terminal_argument_name] = terminal_value
            steps.append(step_payload)
            logger.info("Agent produced %s during forced closeout", terminal_tool_name)
            return terminal_value
        return None

    def _extract_plain_forced_closeout_text(self, text: str | None) -> str | None:
        """Return fallback free text only when it is not another JSON tool call."""
        candidate = (text or "").strip()
        if not candidate:
            return None
        if self._parse_tool_calls(candidate):
            return None
        return candidate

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
            metrics.total_thinking_tokens += getattr(llm_client.last_usage, 'thinking_tokens', 0)
        return response if isinstance(response, str) else str(response)

    def _parse_tool_call(self, text: str) -> dict[str, Any] | None:
        """
        Try to parse a JSON tool-call object from LLM response text.

        Returns the parsed dict or None if parsing fails.
        """
        tool_calls = self._parse_tool_calls(text)
        return tool_calls[0] if tool_calls else None

    def _parse_tool_calls(self, text: str) -> list[dict[str, Any]]:
        """Parse one or more JSON tool-call objects from LLM response text."""
        text = text.strip()
        parsed: list[dict[str, Any]] = []
        seen: set[str] = set()

        def add_candidate(candidate: str) -> None:
            try:
                obj = json.loads(candidate)
            except json.JSONDecodeError:
                return

            items = obj if isinstance(obj, list) else [obj]
            for item in items:
                if not isinstance(item, dict) or "tool" not in item:
                    continue
                key = json.dumps(item, ensure_ascii=False, sort_keys=True)
                if key in seen:
                    continue
                seen.add(key)
                parsed.append(item)

        add_candidate(text)
        if parsed:
            return parsed

        for block in re.findall(r"```(?:json)?\s*(.*?)\s*```", text, re.DOTALL):
            add_candidate(block)
            for candidate in self._extract_json_objects(block):
                add_candidate(candidate)

        for candidate in self._extract_json_objects(text):
            add_candidate(candidate)

        return parsed

    @staticmethod
    def _truncate_for_llm(text: str, max_chars: int) -> str:
        """Truncate long tool output before sending it back to the model."""
        if max_chars <= 0 or len(text) <= max_chars:
            return text
        suffix = f"\n...[truncated {len(text) - max_chars} chars]"
        return text[:max_chars] + suffix

    @staticmethod
    def _canonicalize_tool_call(tool_call: dict[str, Any]) -> str:
        """Normalize tool call JSON to a compact canonical representation."""
        arguments = tool_call.get("arguments", {})
        if not isinstance(arguments, dict):
            arguments = {}
        payload = {
            "tool": str(tool_call.get("tool", "")),
            "arguments": arguments,
        }
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    @classmethod
    def _canonicalize_tool_calls(cls, tool_calls: list[dict[str, Any]]) -> str:
        """Normalize one or more tool calls to a compact canonical representation."""
        if len(tool_calls) <= 1:
            return cls._canonicalize_tool_call(tool_calls[0])

        payload = []
        for tool_call in tool_calls:
            arguments = tool_call.get("arguments", {})
            if not isinstance(arguments, dict):
                arguments = {}
            payload.append({
                "tool": str(tool_call.get("tool", "")),
                "arguments": arguments,
            })
        return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))

    @staticmethod
    def _normalize_sql(sql: str) -> str:
        """Normalize SQL for exact-match validation checks."""
        normalized = re.sub(r"\s+", " ", (sql or "").strip())
        if normalized.endswith(";"):
            normalized = normalized[:-1].strip()
        return normalized

    @staticmethod
    def _is_successful_tool_result(tool_result: str) -> bool:
        """Treat non-error tool output as a successful validation."""
        if not tool_result:
            return False
        try:
            payload = json.loads(tool_result)
        except json.JSONDecodeError:
            return not tool_result.startswith("Error:")

        if isinstance(payload, dict) and payload.get("status") == "error":
            return False
        return True

    @staticmethod
    def _extract_outermost_json(text: str) -> str | None:
        """
        Find the first complete top-level JSON object in *text* by counting
        braces.  Returns the JSON string or None if none is found.
        """
        objects = AgentStrategy._extract_json_objects(text)
        return objects[0] if objects else None

    @staticmethod
    def _extract_json_objects(text: str) -> list[str]:
        """Extract all complete top-level JSON objects from text."""
        objects: list[str] = []
        start: int | None = None

        depth = 0
        in_string = False
        escape_next = False

        for i, ch in enumerate(text):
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
                if depth == 0:
                    start = i
                depth += 1
            elif ch == "}" and depth > 0:
                depth -= 1
                if depth == 0 and start is not None:
                    objects.append(text[start : i + 1])
                    start = None

        return objects
