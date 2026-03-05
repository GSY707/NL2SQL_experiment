"""
Prompt Builder

Builds prompts for various strategies.
"""

import logging
from typing import Optional

logger = logging.getLogger(__name__)


class PromptBuilder:
    """Builds prompts for LLM queries."""
    
    @staticmethod
    def build_direct_prompt(
        db_id: str,
        schema: str,
        question: str,
        system_prompt: Optional[str] = None
    ) -> tuple[str, str]:
        """
        Build prompt for direct baseline strategy.
        
        Args:
            db_id: Database ID
            schema: Serialized schema
            question: Natural language question
            system_prompt: Optional custom system prompt
            
        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        if system_prompt is None:
            system_prompt = """You are a SQL expert. Given a database schema and a natural language question, generate a correct SQLite query that answers the question.

Rules:
1. Output ONLY the SQL query, without any explanation or markdown formatting
2. Use standard SQLite syntax
3. Column and table names are case-sensitive
4. Pay attention to foreign key relationships
5. Use appropriate JOIN clauses when querying multiple tables
6. Return an empty result if the question cannot be answered with the given schema

Output format: Plain SQL query on a single line or multiple lines."""
        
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
        system_prompt: Optional[str] = None
    ) -> tuple[str, str]:
        """
        Build prompt for few-shot baseline strategy.
        
        Args:
            db_id: Database ID
            schema: Serialized schema
            question: Natural language question
            examples: List of example dicts with 'question' and 'sql' keys
            system_prompt: Optional custom system prompt
            
        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        if system_prompt is None:
            system_prompt = """You are a SQL expert. I will provide you with some examples of natural language questions and their corresponding SQL queries. Learn from these examples and generate a correct SQL query for the new question.

Rules:
1. Study the examples carefully to understand the SQL patterns
2. Output ONLY the SQL query for the new question
3. Do not include explanations or markdown formatting
4. Follow the same query structure as the examples when applicable"""
        
        # Build few-shot examples text
        examples_text = ""
        for idx, example in enumerate(examples, 1):
            examples_text += f"""Example {idx}:
Question: {example['question']}
SQL: {example['sql']}

"""
        
        user_prompt = f"""Here are some example question-SQL pairs:

{examples_text}Now, solve this new question:

Database: {db_id}

Schema:
{schema}

Question: {question}

SQL Query:"""
        
        return system_prompt, user_prompt
    
    @staticmethod
    def build_fewshot_pro_prompt(
        db_id: str,
        schema: str,
        question: str,
        similar_case: dict,
        system_prompt: Optional[str] = None
    ) -> tuple[str, str]:
        """
        Build prompt for few-shot pro strategy (with vector-retrieved similar case).
        
        Args:
            db_id: Database ID
            schema: Serialized schema
            question: Natural language question
            similar_case: Dict with similar case details
            system_prompt: Optional custom system prompt
            
        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        if system_prompt is None:
            system_prompt = """You are a SQL expert. I will provide you with a similar logic reference case. Use this case to guide your thinking, but adapt it to the new question and schema.

Important: The reference case uses DIFFERENT database and parameters. Do NOT copy it directly. Extract the LOGIC and APPROACH only."""
        
        # Format similar case
        case_text = f"""Question: {similar_case['question']}
SQL Logic: {similar_case.get('logic', similar_case.get('sql', ''))}"""
        
        user_prompt = f"""Reference Case (for logical guidance only):
{case_text}

Your Task:

Database: {db_id}

Schema:
{schema}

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
        system_prompt: Optional[str] = None
    ) -> tuple[str, str]:
        """
        Build prompt for self-correction strategy.
        
        Args:
            db_id: Database ID
            schema: Serialized schema
            question: Natural language question
            previous_sql: Previously generated SQL that had errors
            error_message: Error message from execution
            system_prompt: Optional custom system prompt
            
        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        if system_prompt is None:
            system_prompt = """You are a SQL expert. Your previous SQL query had an error. Analyze the error and generate a corrected version.

Rules:
1. Carefully read the error message
2. Identify the issue in the previous SQL
3. Generate a corrected SQL query
4. Output ONLY the corrected SQL query"""
        
        user_prompt = f"""Database: {db_id}

Schema:
{schema}

Question: {question}

Your previous SQL:
{previous_sql}

Error message:
{error_message}

Generate the corrected SQL query:"""
        
        return system_prompt, user_prompt

    # ------------------------------------------------------------------
    # Workflow strategy prompts
    # ------------------------------------------------------------------

    @staticmethod
    def build_workflow_phase1_prompt(
        db_id: str,
        schema: str,
        question: str,
    ) -> tuple[str, str]:
        """
        Phase 1 of the workflow strategy: schema analysis.

        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        system_prompt = """You are a database analyst. Your task is to identify which tables and columns are relevant to answer the given question.

Output format (follow exactly):
Relevant Tables: [table1, table2, ...]
Relevant Columns: [table1.col1, table1.col2, table2.col1, ...]
Reasoning: [Brief explanation]"""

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
        """
        Phase 2 of the workflow strategy: SQL generation from selected schema.

        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        system_prompt = """You are a SQL query generator. Based on the selected schema, generate a SQL query to answer the question.

Rules:
- Use ONLY the provided tables and columns
- Output ONLY the SQL query without explanation"""

        user_prompt = f"""Question: {question}

Relevant Schema:
{selected_schema}

Generate the SQL query:"""

        return system_prompt, user_prompt

    @staticmethod
    def build_workflow_phase3_prompt(
        question: str,
        selected_schema: str,
        generated_sql: str,
    ) -> tuple[str, str]:
        """
        Phase 3 of the workflow strategy: SQL verification and correction.

        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        system_prompt = """You are a SQL reviewer. Check if the generated SQL query correctly answers the question. If there are errors, provide a corrected version.

Output format (follow exactly):
Status: [CORRECT / INCORRECT]
Corrected SQL: [If incorrect, provide the corrected query; otherwise repeat the original SQL]
Reasoning: [Brief explanation]"""

        user_prompt = f"""Question: {question}

Schema:
{selected_schema}

Generated SQL:
{generated_sql}

Review the query:"""

        return system_prompt, user_prompt

    # ------------------------------------------------------------------
    # Agent strategy prompts
    # ------------------------------------------------------------------

    @staticmethod
    def build_agent_initial_prompt(
        db_id: str,
        schema: str,
        question: str,
    ) -> tuple[str, str]:
        """
        Initial prompt for the agent strategy.

        Returns:
            Tuple of (system_prompt, user_prompt)
        """
        system_prompt = """You are a SQL expert with access to tools. Your goal is to generate a correct SQL query for the given question.

Available Tools:
1. execute_sql(query): Execute a SQL query and see the result or error
2. inspect_values(table, column, value): Check if a specific value exists in a table column

When you need to use a tool, respond ONLY with a JSON object in this exact format:
{"tool": "execute_sql", "arguments": {"query": "SELECT ..."}}
or
{"tool": "inspect_values", "arguments": {"table": "table_name", "column": "col_name", "value": "search_value"}}

When you have the final answer, respond with:
{"tool": "final_answer", "arguments": {"sql": "SELECT ..."}}

Think step by step. Verify your query using execute_sql before submitting."""

        user_prompt = f"""Database: {db_id}

Schema:
{schema}

Question: {question}

Generate the correct SQL query. Use tools as needed."""

        return system_prompt, user_prompt

    @staticmethod
    def build_agent_tool_result_prompt(
        tool_name: str,
        tool_result: str,
    ) -> str:
        """
        Build the tool result message to append to agent conversation.

        Returns:
            Tool result message string
        """
        return f"""Tool: {tool_name}
Result: {tool_result}

Continue reasoning and use another tool or provide the final_answer."""
