"""

存在问题，见todo

Few-Shot Pro Strategy

Retrieves semantically similar training examples from a ChromaDB vector store
and uses them as a logical reference (not direct copy) when generating SQL.

Usage requires a pre-built index.  If the index is unavailable the strategy
falls back gracefully to the standard direct-baseline behaviour.

Index construction:
  python -m src.strategies.build_fewshot_pro_index \\
      --dataset spider --split train --model <model> --output data/fewshot_pro_chromadb
"""

import logging
import os
from typing import Any

from ..data_loader.models import Sample
from .base import BaseStrategyExecutor
from .models import StrategyMetrics
from .prompt_builder import PromptBuilder

logger = logging.getLogger(__name__)

# Default ChromaDB index path relative to project root
_DEFAULT_INDEX_PATH = "data/fewshot_pro_chromadb"
_COLLECTION_NAME = "fewshot_pro_cases"


class FewShotProStrategy(BaseStrategyExecutor):
    """
    Few-Shot Pro strategy using vector-retrieved similar cases.

    The strategy:
    1. Retrieves the most semantically similar training case from ChromaDB.
    2. Extracts its pre-computed *logic chain* (abstract reasoning steps).
    3. Feeds the logic chain as a reference hint to the LLM.
    4. Generates SQL guided by the reference but adapted to the new schema.
    """

    def __init__(self, config: dict[str, Any]):
        super().__init__(config)
        self._collection = None
        self._init_vector_store(config)

    def _init_vector_store(self, config: dict[str, Any]) -> None:
        """Initialise ChromaDB collection (optional — failure is non-fatal)."""
        fewshot_pro_cfg = config.get("strategies", {}).get("fewshot_pro", {})
        index_path: str = fewshot_pro_cfg.get("index_path", "")

        if not index_path:
            # Resolve default path relative to project root
            base_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.join(base_dir, "../../")
            index_path = os.path.join(project_root, _DEFAULT_INDEX_PATH)

        if not os.path.exists(index_path):
            logger.warning(
                f"FewShotPro: index not found at '{index_path}'. "
                "Strategy will fall back to direct baseline. "
                "Run src.strategies.build_fewshot_pro_index to build the index."
            )
            return

        try:
            import chromadb

            client = chromadb.PersistentClient(path=index_path)
            collections = [c.name for c in client.list_collections()]
            if _COLLECTION_NAME not in collections:
                logger.warning(
                    f"FewShotPro: collection '{_COLLECTION_NAME}' not found in '{index_path}'. "
                    "Falling back to direct baseline."
                )
                return
            self._collection = client.get_collection(_COLLECTION_NAME)
            logger.info(
                f"FewShotPro: loaded collection '{_COLLECTION_NAME}' "
                f"({self._collection.count()} entries)"
            )
        except Exception as exc:
            logger.warning(f"FewShotPro: failed to load ChromaDB index: {exc}")

    def get_strategy_name(self) -> str:
        return "fewshot_pro"

    def _execute_strategy(
        self,
        sample: Sample,
        llm_client: Any,
        strategy_config: dict[str, Any],
        metrics: StrategyMetrics,
    ) -> tuple[str | None, dict[str, Any]]:
        """Execute Few-Shot Pro strategy."""
        schema_text = self._serialize_schema(sample, sample.question)

        # ── Retrieve similar case ─────────────────────────────────────
        similar_case = self._retrieve_similar_case(
            question=sample.question,
            strategy_config=strategy_config,
        )

        if similar_case:
            system_prompt, user_prompt = PromptBuilder.build_fewshot_pro_prompt(
                db_id=sample.db_id,
                schema=schema_text,
                question=sample.question,
                similar_case=similar_case,
            )
            retrieval_status = "hit"
        else:
            # Graceful fallback to direct baseline
            logger.info(
                f"FewShotPro: no similar case found for sample '{sample.sample_id}'; "
                "falling back to direct baseline."
            )
            system_prompt, user_prompt = PromptBuilder.build_direct_prompt(
                db_id=sample.db_id,
                schema=schema_text,
                question=sample.question,
            )
            retrieval_status = "miss"

        response = self._call_llm(llm_client, system_prompt, user_prompt, metrics)
        predicted_sql = self.sql_extractor.extract(response)

        intermediate = {
            "schema_text": schema_text,
            "retrieval_status": retrieval_status,
            "similar_case": similar_case,
            "response": response,
        }

        return predicted_sql, intermediate

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _retrieve_similar_case(
        self,
        question: str,
        strategy_config: dict[str, Any],
    ) -> dict[str, Any] | None:
        """Query ChromaDB for the most similar training case."""
        if self._collection is None:
            return None

        fewshot_pro_cfg = strategy_config.get("strategies", {}).get("fewshot_pro", {})
        n_results: int = fewshot_pro_cfg.get("n_results", 1)
        similarity_threshold: float = fewshot_pro_cfg.get("similarity_threshold", 0.0)

        try:
            results = self._collection.query(
                query_texts=[question],
                n_results=n_results,
            )
            if not results["ids"] or not results["ids"][0]:
                return None

            # Use the top result
            doc_question = results["documents"][0][0]
            metadata = results["metadatas"][0][0]
            # ChromaDB returns L2 distances; convert to cosine-like similarity
            distance = results["distances"][0][0] if results.get("distances") else 1.0
            similarity = max(0.0, 1.0 - distance)

            if similarity < similarity_threshold:
                logger.debug(
                    f"FewShotPro: top result similarity {similarity:.3f} "
                    f"below threshold {similarity_threshold}; skipping."
                )
                return None

            return {
                "question": doc_question,
                "logic": metadata.get("logic_chain", ""),
                "sql": metadata.get("gold_sql", ""),
                "similarity": similarity,
            }

        except Exception as exc:
            logger.warning(f"FewShotPro: ChromaDB query failed: {exc}")
            return None
