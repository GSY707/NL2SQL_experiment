"""Prompt builders for the agent_multi_role strategy."""

from __future__ import annotations


class MultiRolePrompts:
    """Prompts for the multi-role agent strategy (selector → decomposer → refiner)."""

    @staticmethod
    def build_multi_role_selector_prompt(
        db_id: str,
        question: str,
        table_list: str,
    ) -> tuple[str, str]:
        """
        Role 1 (Selector): identify relevant tables and columns.

        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        system_prompt = """You are a senior DBA. Your role is to identify which tables and columns are needed to answer the question.

Do NOT generate SQL. Only identify the relevant schema elements.

Output format (follow exactly):
Selected Tables: [table1, table2, ...]
Selected Columns: [table1.col1, table2.col2, ...]"""

        user_prompt = f"""Database: {db_id}

Database Tables:
{table_list}

Question: {question}

Identify the relevant tables and columns:"""

        return system_prompt, user_prompt

    @staticmethod
    def build_multi_role_decomposer_prompt(
        question: str,
        selected_schema: str,
    ) -> tuple[str, str]:
        """
        Role 2 (Decomposer): translate question into step-by-step SQL plan.

        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        system_prompt = """You are a SQL planning expert. Based on the selected schema, decompose the question into a step-by-step SQL construction plan.

Do NOT write the actual SQL yet. Focus on the LOGIC.

Output format (Intermediate Representation):
Step 1: [High-level operation, e.g., "Join table A and B on foreign key"]
Step 2: [e.g., "Filter rows where column X = value Y"]
Step 3: [e.g., "Aggregate by column Z and count"]
..."""

        user_prompt = f"""Selected Schema:
{selected_schema}

Question: {question}

Decompose the question into a step-by-step plan:"""

        return system_prompt, user_prompt

    @staticmethod
    def build_multi_role_refiner_initial_prompt(
        question: str,
        selected_schema: str,
        plan: str,
    ) -> tuple[str, str]:
        """
        Role 3 (Refiner): translate plan into SQL, verify with tools.

        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        system_prompt = """You are a SQL code generator. Based on the plan from the Decomposer, write the actual SQL query and verify it.

Available Tools:
1. inspect_values(table, column, value): Check if a value exists before using it in a WHERE clause
2. execute_sql(query): Execute and verify the query

When you need to use a tool, respond ONLY with a JSON object in this exact format:
{"tool": "execute_sql", "arguments": {"query": "SELECT ..."}}
or
{"tool": "inspect_values", "arguments": {"table": "table_name", "column": "col_name", "value": "search_value"}}

When you have the final answer, respond with:
{"tool": "final_answer", "arguments": {"sql": "SELECT ..."}}

Workflow:
1. Translate the plan into SQL
2. Use inspect_values() for any string literals in WHERE clause (defensive check)
3. Execute the SQL with execute_sql()
4. If errors occur, debug and retry"""

        user_prompt = f"""Selected Schema:
{selected_schema}

Plan:
{plan}

Question: {question}

Generate and verify the SQL query:"""

        return system_prompt, user_prompt
