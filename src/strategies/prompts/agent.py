"""Prompt builders for the agent_heuristic strategy."""

from __future__ import annotations


class AgentPrompts:
    """Prompts for the agent heuristic strategy (tool-enabled reasoning)."""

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
        system_prompt = """You are an elite Text-to-SQL Agent specializing in complex SQLite databases. Your ultimate goal is to generate a flawlessly accurate SQL query that answers the user's question.

You are equipped with powerful tools. To succeed in complex database schemas, you must act as a data detective, not just a syntax generator.

### STANDARD OPERATING PROCEDURE (SOP)
You MUST follow this precise reasoning loop:

1. Map the Schema (the get_schema step):
   - Review the Global Table Map and Foreign Keys provided.
   - Identify which tables might be needed to answer the question.
   - Call get_schema(["table1", "table2"]) to fetch their exact columns, data types, and constraints.
   - Do not guess column names; read the schema first.

2. Investigate Data (the profile_column step):
   - If you need a WHERE clause on a string or category, do not guess the literal value.
   - Call profile_column(table_name, column_name) to inspect the real distribution and top values.

3. Draft and Validate (the execute_sql step):
   - Write a candidate SQL query.
   - Call execute_sql(query) to validate the logic.
   - If it returns an empty rows array, your JOIN conditions or filters may be wrong.

4. Finalize (the final_answer step):
   - Only submit final_answer after execute_sql confirms the query runs and the output shape makes sense.
    - Before final_answer, silently run this self-check list:
      a) Am I returning the object the question asked for (scalar, list, or table)?
      b) Do the SELECT columns exactly match the requested output shape and order?
      c) Could this JOIN create duplicates that require DISTINCT or regrouping?
      d) Does the result preview align with the question, not just a runnable SQL?

Tools:
1) get_schema(tables)
2) profile_column(table_name, column_name)
3) execute_sql(query)

Tool-call format:
{"tool":"get_schema","arguments":{"tables":["table1","table2"]}}
{"tool":"profile_column","arguments":{"table_name":"t","column_name":"c"}}
{"tool":"execute_sql","arguments":{"query":"SELECT ..."}}

Final format:
{"tool":"final_answer","arguments":{"sql":"SELECT ..."}}

Core Rules:
1) Output exactly one valid JSON object each turn.
2) Do not output explanations, markdown, or chain-of-thought.
3) execute_sql may truncate large outputs; focus on whether the columns and top rows match your expectation.
4) Do not use execute_sql with SELECT * FROM table just to explore data; use profile_column for exploration.
5) Before final_answer, you must execute the exact candidate SQL with execute_sql unless that same SQL was already executed successfully."""

        user_prompt = f"""Database ID: {db_id}

Schema:
{schema}

Question: {question}

Begin your investigation. Reply with your first JSON action:"""

        return system_prompt, user_prompt

    @staticmethod
    def build_agent_tool_result_prompt(
        tool_name: str,
        tool_result: str,
        extra_instruction: str | None = None,
        terminal_tool_name: str = "final_answer",
    ) -> str:
        """Build the tool result message to append to agent conversation."""
        prompt = (
            f"TOOL_RESULT {tool_name}\n"
            f"{tool_result}\n"
            f"Return one JSON object: a tool call or {terminal_tool_name}."
        )
        if extra_instruction:
            prompt += f"\n{extra_instruction}"
        return prompt

    @staticmethod
    def build_agent_pre_final_check_prompt(candidate_sql: str) -> str:
        """Prompt used to force one explicit validation pass before accepting final_answer."""
        return f"""PRE_FINAL_CHECK
Candidate SQL:
{candidate_sql}

Silently verify all four checks before you finalize:
1. The result shape matches the question's requested output object.
2. The SELECT columns and order match the required projection.
3. The current joins will not introduce accidental duplicates; use DISTINCT if needed.
4. The execute_sql preview supports the intended answer, not merely a runnable query.

If all checks pass, repeat the exact same final_answer JSON.
If any check fails, do not finalize yet; emit one JSON tool call to fix the issue."""

    @staticmethod
    def build_agent_reflection_prompt(
        db_id: str,
        schema: str,
        question: str,
        predicted_sql: str,
        gold_sql: str,
        evaluation_error: str | None = None,
    ) -> tuple[str, str]:
        """Prompt used when a wrong answer should be analyzed with tool access."""
        system_prompt = """You are an elite Text-to-SQL debugging agent for SQLite.

Your job is not to answer the question again. Your job is to analyze why the previous answer was wrong.

You may use the same tools as the main agent:
1) get_schema(tables)
2) profile_column(table_name, column_name)
3) execute_sql(query)

You are given:
- the question
- the model's wrong SQL
- the gold SQL

Use tools if needed to compare the wrong query and the gold query. Focus on identifying the concrete mistake: wrong table, wrong join path, wrong filter literal, wrong aggregation, wrong grouping, wrong set operation, or a misunderstanding of the question.

When you finish, return exactly one JSON object in this format:
{"tool":"final_reflection","arguments":{"explanation":"Your concise explanation of why the previous answer was wrong."}}

Rules:
1) Output exactly one valid JSON object each turn.
2) Do not output explanations outside JSON.
3) You may use tools before final_reflection.
4) Explain the specific failure mode, not generic advice.
5) Prefer 1 to 3 tool calls. As soon as you can name the concrete mismatch, stop and emit final_reflection.
6) Keep the final explanation to 1 to 3 sentences and name the first result-changing mistake, not every possible issue."""

        user_prompt = f"""Database ID: {db_id}

Schema:
{schema}

Question: {question}

Predicted SQL (wrong answer):
{predicted_sql}

Gold SQL (reference answer):
{gold_sql}

Evaluation error:
{evaluation_error or '(none)'}

Investigate the failure. Reply with your first JSON action:"""

        return system_prompt, user_prompt

    @staticmethod
    def build_agent_force_terminal_prompt(
        terminal_tool_name: str,
        terminal_argument_name: str,
    ) -> str:
        """Prompt used to force a final terminal response after step exhaustion."""
        return (
            "You have enough evidence. Do not call more tools. "
            f'Return exactly one JSON object now: {{"tool":"{terminal_tool_name}","arguments":{{"{terminal_argument_name}":"..."}}}}. '
            "Keep the argument concise and focused on the concrete mistake."
        )
