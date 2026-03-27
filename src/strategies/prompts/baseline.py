"""Prompt builders for baseline_direct and baseline_fewshot strategies."""

from __future__ import annotations

from typing import Optional


class BaselinePrompts:
    """Prompts for the direct and few-shot baseline strategies."""

    @staticmethod
    def build_direct_prompt(
        db_id: str,
        schema: str,
        question: str,
        system_prompt: Optional[str] = None,
    ) -> tuple[str, str]:
        """
        Build prompt for direct baseline strategy.

        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        if system_prompt is None:
            system_prompt = (
                "You are a SQL expert. Generate a correct SQLite query for the "
                "given question and schema.\n\n"
                "Rules:\n"
                "1. Output ONLY the SQL query, no explanation or markdown\n"
                "2. Use standard SQLite syntax; names are case-sensitive\n"
                "3. Use JOINs with foreign keys when querying multiple tables"
            )

        user_prompt = f"""Database: {db_id}

Schema:
{schema}

Question: {question}

Generate the SQL query:"""

        return system_prompt, user_prompt

    @staticmethod
    def build_fewshot_prompt(
        db_id: str,
        schema: str,
        question: str,
        examples: list[dict],
        system_prompt: Optional[str] = None,
    ) -> tuple[str, str]:
        """
        Build prompt for few-shot baseline strategy.

        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        if system_prompt is None:
            system_prompt = (
                "You are a SQL expert. Study the examples below, then generate "
                "a correct SQLite query for the new question.\n\n"
                "Rules:\n"
                "1. Output ONLY the SQL query, no explanation or markdown\n"
                "2. Follow similar patterns as the examples when applicable"
            )

        examples_text = ""
        for idx, example in enumerate(examples, 1):
            examples_text += (
                f"Example {idx}:\n"
                f"Question: {example['question']}\n"
                f"SQL: {example['sql']}\n\n"
            )

        user_prompt = f"""Database: {db_id}

Schema:
{schema}

Here are some example question-SQL pairs:

{examples_text}Now, solve this new question:

Question: {question}

SQL Query:"""

        return system_prompt, user_prompt
