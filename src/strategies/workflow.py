"""
Workflow Strategy

Multi-step reasoning strategy:
  Phase 1 — Schema Analysis   (identify relevant tables/columns)
  Phase 2 — SQL Generation    (generate SQL from reduced schema)
  Phase 3 — Verification      (review and optionally correct the SQL)
"""

import logging
import re
from typing import Any

from ..data_loader.models import Sample
from .base import BaseStrategyExecutor
from .models import StrategyMetrics
from .prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)


class WorkflowStrategy(BaseStrategyExecutor):
    """Three-phase workflow strategy for NL2SQL generation."""

    def get_strategy_name(self) -> str:
        return "workflow"

    def _execute_strategy(
        self,
        sample: Sample,
        llm_client: Any,
        strategy_config: dict[str, Any],
        metrics: StrategyMetrics,
    ) -> tuple[str | None, dict[str, Any]]:
        """Execute three-phase workflow strategy."""
        schema_text = self._serialize_schema(sample, sample.question)

        # ── Phase 1: Schema Analysis ──────────────────────────────────
        sys1, usr1 = PromptBuilder.build_workflow_phase1_prompt(
            db_id=sample.db_id,
            schema=schema_text,
            question=sample.question,
        )
        phase1_response = self._call_llm(llm_client, sys1, usr1, metrics)
        selected_schema = self._extract_selected_schema(phase1_response, schema_text)

        logger.debug(f"Phase 1 complete for {sample.sample_id}")

        # ── Phase 2: SQL Generation ───────────────────────────────────
        sys2, usr2 = PromptBuilder.build_workflow_phase2_prompt(
            db_id=sample.db_id,
            question=sample.question,
            selected_schema=selected_schema,
        )
        phase2_response = self._call_llm(llm_client, sys2, usr2, metrics)
        generated_sql = self.sql_extractor.extract(phase2_response)

        logger.debug(f"Phase 2 complete for {sample.sample_id}")

        if not generated_sql:
            return None, {
                "phase1_response": phase1_response,
                "phase2_response": phase2_response,
                "selected_schema": selected_schema,
                "error": "Failed to extract SQL in Phase 2",
            }

        # ── Phase 3: Verification ─────────────────────────────────────
        sys3, usr3 = PromptBuilder.build_workflow_phase3_prompt(
            question=sample.question,
            selected_schema=selected_schema,
            generated_sql=generated_sql,
        )
        phase3_response = self._call_llm(llm_client, sys3, usr3, metrics)
        final_sql = self._extract_reviewed_sql(phase3_response, generated_sql)

        logger.debug(f"Phase 3 complete for {sample.sample_id}")

        intermediate = {
            "selected_schema": selected_schema,
            "phase1_response": phase1_response,
            "phase2_response": phase2_response,
            "phase3_response": phase3_response,
            "generated_sql": generated_sql,
        }

        return final_sql, intermediate

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _extract_selected_schema(self, phase1_response: str, full_schema: str) -> str:
        """
        Parse the Phase 1 response to build a reduced schema string.

        The LLM is asked to list relevant tables/columns.  We attempt to
        extract that information and return a summary; if parsing fails we
        fall back to the full schema so Phase 2 still works correctly.
        """
        tables_match = re.search(
            r"Relevant Tables:\s*\[([^\]]+)\]", phase1_response, re.IGNORECASE
        )
        columns_match = re.search(
            r"Relevant Columns:\s*\[([^\]]+)\]", phase1_response, re.IGNORECASE
        )

        if not tables_match and not columns_match:
            logger.debug("Phase 1 parsing failed; using full schema for Phase 2")
            return full_schema

        lines = ["Selected Schema (from Phase 1 analysis):"]
        if tables_match:
            lines.append(f"Tables: {tables_match.group(1).strip()}")
        if columns_match:
            lines.append(f"Columns: {columns_match.group(1).strip()}")

        # Append the full schema as context so the generator has DDL details
        lines.append("")
        lines.append("Full Schema (for reference):")
        lines.append(full_schema)

        return "\n".join(lines)

    def _extract_reviewed_sql(self, phase3_response: str, fallback_sql: str) -> str | None:
        """
        Parse the Phase 3 review response to extract the (possibly corrected) SQL.

        Expected format:
            Status: CORRECT / INCORRECT
            Corrected SQL: <sql>
        """
        # Try to parse "Corrected SQL:" line
        corrected_match = re.search(
            r"Corrected SQL:\s*(.*?)(?:\n(?:Reasoning|Status)|$)",
            phase3_response,
            re.DOTALL | re.IGNORECASE,
        )
        if corrected_match:
            candidate = corrected_match.group(1).strip()
            sql = self.sql_extractor.extract(candidate) or candidate
            if sql:
                return sql

        # If Phase 3 says CORRECT, the original SQL is fine
        if re.search(r"Status:\s*CORRECT", phase3_response, re.IGNORECASE):
            return fallback_sql

        # Last resort: try to extract any SQL from the Phase 3 response
        sql = self.sql_extractor.extract(phase3_response)
        return sql if sql else fallback_sql
