"""Prompt builders for self_correction and baseline_fewshot_pro strategies."""

from __future__ import annotations

from typing import Optional


class CorrectionPrompts:
    """Prompts for the self-correction and few-shot pro strategies."""

    @staticmethod
    def build_fewshot_pro_case_generation_prompt(
        question: str,
        gold_sql: str,
        schema: str | None = None,
    ) -> tuple[str, str]:
        """
        Build prompt for Few-shot Pro case generation step.

        Given the current sample's question and gold_sql, ask the LLM
        to produce an abstract logic chain that can be used as a reference hint
        without directly revealing the answer.

        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        system_prompt = (
            "You are a SQL teacher. Given a correct SQL query and its question, "
            "generate a logical thinking reference that guides students without "
            "revealing the exact answer."
        )

        user_prompt = f"""Your task:
1. Analyze the logic behind this SQL query
2. Replace specific table/column names and values with placeholders (e.g., "TableA", "ColumnX", "ValueY")
3. Output a step-by-step logical chain that guides students to construct a similar query

Output format:
Step 1: [Logical step 1]
Step 2: [Logical step 2]
...

Do NOT reveal the exact table names, column names, or SQL syntax from the correct answer.

Question: {question}
Correct SQL: {gold_sql}"""

        return system_prompt, user_prompt

    @staticmethod
    def build_fewshot_pro_prompt(
        db_id: str,
        schema: str,
        question: str,
        logic_chain: str,
        system_prompt: Optional[str] = None,
    ) -> tuple[str, str]:
        """
        Build prompt for few-shot pro strategy SQL generation step.

        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        if system_prompt is None:
            system_prompt = (
                "You are a SQL expert. I will provide you with a similar logic "
                "reference case. Use this case to guide your thinking, but adapt "
                "it to the new question and schema.\n\n"
                "Important: The reference case uses DIFFERENT database and parameters. "
                "Do NOT copy it directly. Extract the LOGIC and APPROACH only.\n\n"
                "Output your reasoning steps followed by ONLY the SQL query. "
                "Do NOT include any explanation after the SQL."
            )

        user_prompt = f"""Database: {db_id}

Schema:
{schema}

Reference Case (for logical guidance only):
{logic_chain}

Question: {question}

Generate the SQL query:"""

        return system_prompt, user_prompt

    @staticmethod
    def build_self_correction_prompt(
        db_id: str,
        schema: str,
        question: str,
        previous_sql: str,
        error_message: str,
        system_prompt: Optional[str] = None,
    ) -> tuple[str, str]:
        """
        Build prompt for self-correction strategy.

        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        if system_prompt is None:
            system_prompt = (
                "You are a SQL expert. Your previous query had an error. "
                "Analyze the error and output ONLY the corrected SQL query."
            )

        user_prompt = f"""Database: {db_id}

Schema:
{schema}

Your previous SQL:
{previous_sql}

Error message:
{error_message}

Question: {question}

Generate the corrected SQL query:"""

        return system_prompt, user_prompt
