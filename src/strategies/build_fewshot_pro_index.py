"""
Few-Shot Pro Index Builder

Pre-processes training samples and builds a ChromaDB vector index.
Each training sample is stored with:
  - document: the natural language question (used for similarity search)
  - metadata: logic_chain, gold_sql, db_id, dataset

Usage:
    python -m src.strategies.build_fewshot_pro_index \\
        --dataset spider \\
        --split train \\
        --model gpt-4o-mini \\
        --output data/fewshot_pro_chromadb \\
        [--max-samples 500]
"""

import argparse
import logging
import os
import sys
import yaml

logger = logging.getLogger(__name__)

_COLLECTION_NAME = "fewshot_pro_cases"

CASE_GENERATION_PROMPT = """You are a SQL teacher. Given a correct SQL query and its question, generate a logical thinking reference that guides students without revealing the exact answer.

Question: {question}
Correct SQL: {gold_sql}
Schema: {schema}

Your task:
1. Analyse the logic behind this SQL query
2. Replace specific table/column names and values with placeholders (e.g., "TableA", "ColumnX", "ValueY")
3. Output a step-by-step logical chain that guides students to construct a similar query

Output format:
Step 1: [Logical step 1]
Step 2: [Logical step 2]
...

Do NOT reveal the exact table names, column names, or SQL syntax from the correct answer."""


def _generate_logic_chain(sample, llm_client, schema_serializer) -> str:
    """Use LLM to generate an abstract logic chain for a training sample."""
    schema_text = schema_serializer.serialize(sample.schema)
    prompt = CASE_GENERATION_PROMPT.format(
        question=sample.question,
        gold_sql=sample.gold_sql,
        schema=schema_text,
    )
    try:
        return llm_client.generate(
            system_prompt="You are a SQL teacher creating abstract reasoning guidance.",
            user_prompt=prompt,
        ).strip()
    except Exception as exc:
        logger.warning(f"Logic chain generation failed for {sample.sample_id}: {exc}")
        return ""


def build_index(
    dataset: str,
    split: str,
    model: str,
    output_path: str,
    max_samples: int | None = None,
) -> None:
    """Build the ChromaDB index for Few-Shot Pro."""
    import chromadb

    # Locate project root (two levels up from this file)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.join(base_dir, "../../")

    # Load configs
    config_path = os.path.join(project_root, "config.yaml")
    path_config_path = os.path.join(project_root, "path.yaml")

    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    with open(path_config_path, "r", encoding="utf-8") as f:
        path_config = yaml.safe_load(f)

    # Override split in config
    config.setdefault("data_loader", {}).setdefault(dataset, {})["split"] = split

    # Load dataset
    sys.path.insert(0, project_root)
    from src.data_loader.factory import DataLoaderFactory
    from src.data_loader.schema_serializer import SchemaSerializer
    from src.common.llm_client import UnifiedLLMClient

    logger.info(f"Loading {dataset} ({split}) ...")
    bundle = DataLoaderFactory.load_dataset(dataset, path_config, config, apply_sampling=False)
    samples = bundle.samples
    if max_samples:
        samples = samples[:max_samples]
    logger.info(f"Loaded {len(samples)} samples")

    # Initialise ChromaDB
    os.makedirs(output_path, exist_ok=True)
    client = chromadb.PersistentClient(path=output_path)

    # Delete existing collection if present so we start fresh
    try:
        client.delete_collection(_COLLECTION_NAME)
    except Exception:
        pass
    collection = client.create_collection(_COLLECTION_NAME)

    # Initialise LLM and schema serializer
    llm_client = UnifiedLLMClient(model_name=model, config=config)
    schema_serializer = SchemaSerializer(format="compact")

    # Build index
    batch_size = 50
    documents, metadatas, ids = [], [], []

    for idx, sample in enumerate(samples):
        logic_chain = _generate_logic_chain(sample, llm_client, schema_serializer)

        documents.append(sample.question)
        metadatas.append({
            "logic_chain": logic_chain,
            "gold_sql": sample.gold_sql or "",
            "db_id": sample.db_id,
            "dataset": sample.dataset,
        })
        ids.append(f"{sample.dataset}_{sample.sample_id}")

        if len(documents) >= batch_size:
            collection.add(documents=documents, metadatas=metadatas, ids=ids)
            logger.info(f"Indexed {idx + 1}/{len(samples)} samples ...")
            documents, metadatas, ids = [], [], []

    if documents:
        collection.add(documents=documents, metadatas=metadatas, ids=ids)

    logger.info(
        f"Index built successfully: {collection.count()} entries in '{output_path}'"
    )


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description="Build Few-Shot Pro ChromaDB index")
    parser.add_argument("--dataset", required=True, choices=["spider", "bird", "cosql", "spider2"])
    parser.add_argument("--split", default="train")
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--output", default="data/fewshot_pro_chromadb")
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    build_index(
        dataset=args.dataset,
        split=args.split,
        model=args.model,
        output_path=args.output,
        max_samples=args.max_samples,
    )
