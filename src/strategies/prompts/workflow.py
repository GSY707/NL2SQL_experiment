"""Prompt builders for the three-phase workflow strategy."""

from __future__ import annotations


class WorkflowPrompts:
    """Prompts for the three-phase workflow strategy."""

    @staticmethod
    def build_workflow_phase1_prompt(
        db_id: str,
        schema: str,
        question: str,
    ) -> tuple[str, str]:
        """Phase 1: schema analysis — identify relevant tables and columns."""
        system_prompt = """Identify which tables and columns are needed to answer the question.

Output format (follow exactly):
Relevant Tables: [table1, table2, ...]
Relevant Columns: [table1.col1, table1.col2, table2.col1, ...]"""

        user_prompt = f"""Database: {db_id}

Full Schema:
{schema}

Question: {question}

Identify the relevant tables and columns:"""

        return system_prompt, user_prompt

    @staticmethod
    def build_workflow_phase2_prompt(
        db_id: str,
        question: str,
        selected_schema: str,
    ) -> tuple[str, str]:
        """Phase 2: SQL generation from selected schema."""
        system_prompt = (
            "Generate a SQLite query to answer the question using the provided "
            "schema. Output ONLY the SQL, no explanation."
        )

        user_prompt = f"""Relevant Schema:
{selected_schema}

Question: {question}

Generate the SQL query:"""

        return system_prompt, user_prompt

    @staticmethod
    def build_workflow_phase3_prompt(
        question: str,
        selected_schema: str,
        generated_sql: str,
    ) -> tuple[str, str]:
        """Phase 3: SQL verification and correction."""
        system_prompt = """Review whether the SQL query correctly answers the question.

Output format (follow exactly):
Status: [CORRECT / INCORRECT]
Corrected SQL: [If incorrect, provide the corrected query; if correct, repeat the original]"""

        user_prompt = f"""Schema:
{selected_schema}

Generated SQL:
{generated_sql}

Question: {question}

Review the query:"""

        return system_prompt, user_prompt
