"""
Few-Shot Pro Strategy (`baseline_fewshot_pro`)

For each test sample this strategy:
  1. Calls the LLM with the sample's own gold_sql and question to generate an
     abstract logic chain that describes *how* to write the query without
     revealing the exact table/column names.
  2. Uses that logic chain as a reference hint in a second LLM call that
     produces the predicted SQL.

This matches the project definition:
    "发送问题，相关信息，生成要求，并给出一个相似逻辑的案例，使用正确的答案生成这个案例。"

Note: This strategy requires access to `sample.gold_sql` at inference time,
which is available in evaluation settings (the gold answer is known but not
directly handed to the model — only the abstract reasoning chain is passed).
"""

import logging
from typing import Any

from ..data_loader.models import Sample
from .base import BaseStrategyExecutor
from .models import StrategyMetrics
from .prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)


class FewShotProStrategy(BaseStrategyExecutor):
    """
    Few-Shot Pro strategy using LLM-generated logic chains from gold_sql.

    The strategy:
    1. Generates an abstract logic chain from the sample's gold_sql via LLM.
    2. Feeds that logic chain as a reference hint to the LLM.
    3. Generates SQL guided by the reference but adapted to the current schema.
    """

    def get_strategy_name(self) -> str:
        return "baseline_fewshot_pro"

    def _execute_strategy(
        self,
        sample: Sample,
        llm_client: Any,
        strategy_config: dict[str, Any],
        metrics: StrategyMetrics,
    ) -> tuple[str | None, dict[str, Any]]:
        """Execute Few-Shot Pro strategy."""
        schema_text = self._serialize_schema(sample, sample.question)

        # ── Step 1: Generate abstract logic chain from gold_sql ───────
        logic_chain = self._generate_logic_chain(
            sample=sample,
            schema_text=schema_text,
            llm_client=llm_client,
            metrics=metrics,
        )

        # ── Step 2: Generate SQL guided by the logic chain ────────────
        if logic_chain:
            system_prompt, user_prompt = PromptBuilder.build_fewshot_pro_prompt(
                db_id=sample.db_id,
                schema=schema_text,
                question=sample.question,
                logic_chain=logic_chain,
            )
            generation_status = "with_logic_chain"
        else:
            # Graceful fallback to direct baseline when logic chain generation fails
            logger.info(
                f"FewShotPro: logic chain generation failed for sample "
                f"'{sample.sample_id}'; falling back to direct baseline."
            )
            system_prompt, user_prompt = PromptBuilder.build_direct_prompt(
                db_id=sample.db_id,
                schema=schema_text,
                question=sample.question,
            )
            generation_status = "fallback_direct"

        response = self._call_llm(llm_client, system_prompt, user_prompt, metrics)
        predicted_sql = self.sql_extractor.extract(response)

        intermediate = {
            "schema_text": schema_text,
            "generation_status": generation_status,
            "logic_chain": logic_chain,
            "response": response,
        }

        return predicted_sql, intermediate

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _generate_logic_chain(
        self,
        sample: Sample,
        schema_text: str,
        llm_client: Any,
        metrics: StrategyMetrics,
    ) -> str | None:
        """
        Call the LLM to generate an abstract logic chain from the sample's gold_sql.

        The chain describes the reasoning steps in abstract terms (with
        table/column names replaced by placeholders) so that it guides the
        model without revealing the exact answer.
        """
        if not sample.gold_sql:
            logger.warning(
                f"FewShotPro: sample '{sample.sample_id}' has no gold_sql; "
                "cannot generate logic chain."
            )
            return None

        try:
            system_prompt, user_prompt = (
                PromptBuilder.build_fewshot_pro_case_generation_prompt(
                    question=sample.question,
                    gold_sql=sample.gold_sql,
                    schema=schema_text,
                )
            )
            logic_chain = self._call_llm(llm_client, system_prompt, user_prompt, metrics)
            return logic_chain.strip() if logic_chain else None
        except Exception as exc:
            logger.warning(f"FewShotPro: logic chain generation error: {exc}")
            return None

