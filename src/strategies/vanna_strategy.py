"""
Vanna Strategy

Integrates the Vanna RAG framework for SQL generation.

For each database, a Vanna instance is trained with:
  1. DDL (CREATE TABLE statements)
  2. Column descriptions (BIRD-specific)
  3. Question-SQL pairs from same db_id (when available in training set)

The per-database instances are cached in memory during a single run.

Vanna is used through its legacy API (vanna.legacy), which provides
compatibility with the version of Vanna installed in this project.

Important: Vanna's ChromaDB vector store requires embedding-model files
that may be downloaded on first use.  If initialization fails (e.g. no
network in the sandbox), the strategy gracefully falls back to the
direct-baseline approach.
"""

import logging
import os
from typing import Any

from ..data_loader.models import Sample
from ..data_loader.schema_serializer import SchemaSerializer
from .base import BaseStrategyExecutor
from .models import StrategyMetrics
from .prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)

_DEFAULT_CHROMADB_PATH = "data/vanna_chromadb"


class VannaStrategy(BaseStrategyExecutor):
    """
    Vanna RAG strategy.

    Maintains a per-database Vanna instance so that schema training is
    performed only once per database.
    """

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        vanna_cfg = config.get("strategies", {}).get("vanna", {})

        base_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.join(base_dir, "../../")
        default_path = os.path.join(project_root, _DEFAULT_CHROMADB_PATH)

        self._chromadb_path: str = vanna_cfg.get("chromadb_path", default_path)
        self._train_with_ddl: bool = vanna_cfg.get("train_with_ddl", True)
        self._train_with_docs: bool = vanna_cfg.get("train_with_documentation", True)
        self._train_with_sql: bool = vanna_cfg.get("train_with_sql", True)
        self._max_sql_examples: int = vanna_cfg.get("max_sql_examples", 10)
        self._n_results: int = vanna_cfg.get("n_results", 6)
        self._max_prompt_tokens: int = vanna_cfg.get("max_prompt_tokens", 7000)
        self._compact_prompt: bool = vanna_cfg.get("compact_prompt", True)

        # Per-database Vanna instances (db_id -> vanna_instance or None on failure)
        self._vanna_cache: dict[str, Any] = {}
        self._vanna_available = self._check_vanna_available()

    # ------------------------------------------------------------------

    def get_strategy_name(self) -> str:
        return "framework_vanna"

    def _execute_strategy(
        self,
        sample: Sample,
        llm_client: Any,
        strategy_config: dict[str, Any],
        metrics: StrategyMetrics,
    ) -> tuple[str | None, dict[str, Any]]:
        """Execute Vanna strategy."""
        if not self._vanna_available:
            # Graceful degradation to direct baseline
            return self._fallback_direct(
                sample,
                llm_client,
                metrics,
                fallback_reason="vanna_unavailable",
            )

        vanna_instance = self._get_or_create_vanna(sample, llm_client)
        if vanna_instance is None:
            return self._fallback_direct(
                sample,
                llm_client,
                metrics,
                fallback_reason="vanna_init_failed",
            )

        try:
            predicted_sql = vanna_instance.generate_sql(sample.question)
            predicted_sql = self.sql_extractor.extract(predicted_sql) or predicted_sql

            metrics.api_calls += 1
            self._collect_last_usage(llm_client, metrics)

            return predicted_sql, {
                "vanna_used": True,
                "fallback": False,
                "db_id": sample.db_id,
            }
        except Exception as exc:
            logger.warning(f"Vanna generate_sql failed for {sample.sample_id}: {exc}")
            return self._fallback_direct(
                sample,
                llm_client,
                metrics,
                fallback_reason="vanna_generate_failed",
                fallback_error=str(exc),
            )

    # ------------------------------------------------------------------
    # Vanna instance management
    # ------------------------------------------------------------------

    def _check_vanna_available(self) -> bool:
        """Return True if Vanna legacy API can be imported."""
        try:
            from vanna.legacy.chromadb import ChromaDB_VectorStore  # noqa: F401
            from vanna.legacy.base import VannaBase  # noqa: F401
            return True
        except ImportError as exc:
            logger.warning(f"Vanna not available: {exc}. Strategy will use direct baseline.")
            return False

    def _get_or_create_vanna(self, sample: Sample, llm_client: Any) -> Any:
        """Return a trained Vanna instance for the given sample's db_id."""
        db_id = sample.db_id

        if db_id in self._vanna_cache:
            return self._vanna_cache[db_id]

        logger.info(f"Vanna: training new instance for db_id='{db_id}'")

        try:
            vanna_instance = self._build_vanna_instance(llm_client, db_id)
            self._train_vanna(vanna_instance, sample)
            self._vanna_cache[db_id] = vanna_instance
            logger.info(f"Vanna: training complete for db_id='{db_id}'")
            return vanna_instance
        except Exception as exc:
            logger.warning(f"Vanna: failed to create instance for db='{db_id}': {exc}")
            self._vanna_cache[db_id] = None
            return None

    def _build_vanna_instance(self, llm_client: Any, db_id: str) -> Any:
        """Create a Vanna instance combining ChromaDB vector store + custom LLM."""
        from vanna.legacy.chromadb import ChromaDB_VectorStore
        from vanna.legacy.base import VannaBase

        # Use a per-database subdirectory inside the main ChromaDB path
        db_chromadb_path = os.path.join(self._chromadb_path, db_id)
        os.makedirs(db_chromadb_path, exist_ok=True)
        compact_prompt = self._compact_prompt

        class _VannaInstance(ChromaDB_VectorStore, VannaBase):
            """Concrete Vanna class mixing ChromaDB storage with custom LLM."""

            def __init__(self_, config_dict: dict):  # noqa: N805
                ChromaDB_VectorStore.__init__(self_, config=config_dict)
                VannaBase.__init__(self_, config=config_dict)
                self_._llm = llm_client

            def system_message(self_, msg: str) -> dict:  # noqa: N805
                return {"role": "system", "content": msg}

            def user_message(self_, msg: str) -> dict:  # noqa: N805
                return {"role": "user", "content": msg}

            def assistant_message(self_, msg: str) -> dict:  # noqa: N805
                return {"role": "assistant", "content": msg}

            def submit_prompt(self_, prompt: list[dict], **kwargs) -> str:  # noqa: N805
                return self_._llm.call_chat(prompt, temperature=0.0)

            def get_sql_prompt(  # noqa: N805
                self_,
                initial_prompt: str,
                question: str,
                question_sql_list: list,
                ddl_list: list,
                doc_list: list,
                **kwargs,
            ):
                if not compact_prompt:
                    return VannaBase.get_sql_prompt(
                        self_,
                        initial_prompt=initial_prompt,
                        question=question,
                        question_sql_list=question_sql_list,
                        ddl_list=ddl_list,
                        doc_list=doc_list,
                        **kwargs,
                    )

                if initial_prompt is None:
                    initial_prompt = (
                        f"You are a {self_.dialect} expert. "
                        f"Return exactly one executable {self_.dialect} query."
                    )

                initial_prompt = self_.add_ddl_to_prompt(
                    initial_prompt,
                    ddl_list,
                    max_tokens=self_.max_tokens,
                )

                if self_.static_documentation:
                    doc_list = [*doc_list, self_.static_documentation]

                initial_prompt = self_.add_documentation_to_prompt(
                    initial_prompt,
                    doc_list,
                    max_tokens=self_.max_tokens,
                )

                initial_prompt += (
                    "Rules:\n"
                    "1. Output SQL only, no markdown or explanation.\n"
                    "2. Use only tables/columns from the provided context.\n"
                    "3. Keep joins and filters semantically correct.\n"
                )

                message_log = [self_.system_message(initial_prompt)]
                for example in question_sql_list:
                    if example is not None and "question" in example and "sql" in example:
                        message_log.append(self_.user_message(example["question"]))
                        message_log.append(self_.assistant_message(example["sql"]))

                message_log.append(self_.user_message(question))
                return message_log

        return _VannaInstance(
            {
                "path": db_chromadb_path,
                "max_tokens": self._max_prompt_tokens,
                "n_results": self._n_results,
            }
        )

    def _train_vanna(self, vanna_instance: Any, sample: Sample) -> None:
        """Train Vanna instance with DDL and documentation from a sample's schema."""
        schema_serializer = SchemaSerializer(format="create_table")

        # 1. Train DDL
        if self._train_with_ddl:
            ddl = schema_serializer.serialize(sample.schema)
            try:
                vanna_instance.train(ddl=ddl)
            except Exception as exc:
                logger.warning(f"Vanna DDL training failed: {exc}")

        # 2. Train column descriptions (BIRD)
        if self._train_with_docs and sample.dataset == "bird":
            for table in sample.schema.tables:
                for col in table.columns:
                    if col.description:
                        doc = (
                            f"Column {table.table_name}.{col.column_name}: {col.description}"
                        )
                        try:
                            vanna_instance.train(documentation=doc)
                        except Exception as exc:
                            logger.warning(f"Vanna documentation training failed: {exc}")

    # ------------------------------------------------------------------
    # Fallback
    # ------------------------------------------------------------------

    def _fallback_direct(
        self,
        sample: Sample,
        llm_client: Any,
        metrics: StrategyMetrics,
        fallback_reason: str,
        fallback_error: str | None = None,
    ) -> tuple[str | None, dict[str, Any]]:
        """Fall back to direct baseline generation."""
        schema_text = self._serialize_schema(sample, sample.question)
        system_prompt, user_prompt = PromptBuilder.build_direct_prompt(
            db_id=sample.db_id,
            schema=schema_text,
            question=sample.question,
        )
        response = self._call_llm(llm_client, system_prompt, user_prompt, metrics)
        predicted_sql = self.sql_extractor.extract(response)
        return predicted_sql, {
            "vanna_used": False,
            "fallback": True,
            "fallback_reason": fallback_reason,
            "fallback_error": fallback_error,
            "schema_text": schema_text,
            "response": response,
        }

    def _collect_last_usage(self, llm_client: Any, metrics: StrategyMetrics) -> None:
        """Accumulate token usage from llm_client.call_chat-based invocations."""
        usage = getattr(llm_client, "last_usage", None)
        if usage is None:
            return

        metrics.total_input_tokens += int(getattr(usage, "prompt_tokens", 0) or 0)
        metrics.total_output_tokens += int(getattr(usage, "completion_tokens", 0) or 0)
        metrics.total_thinking_tokens += int(getattr(usage, "thinking_tokens", 0) or 0)
