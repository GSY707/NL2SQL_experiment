"""
Spider 2.0 Dataset Loader

Loads data from the Spider 2.0 Lite dataset.
"""

import json
import logging
import os
from typing import Any

from .base import BaseDataLoader
from .models import Sample, SchemaInfo

logger = logging.getLogger(__name__)


class Spider2Loader(BaseDataLoader):
    """Loader for Spider 2.0 Lite dataset."""
    
    def _get_dataset_name(self) -> str:
        return "spider2"
    
    def _load_raw_data(self) -> list[dict]:
        """Load Spider 2.0 JSONL data."""
        split = self.config.get("data_loader", {}).get("spider2", {}).get("split", "lite")
        
        if split == "lite":
            jsonl_path = os.path.join(self.paths["lite"], "spider2lite.jsonl")
        else:
            raise ValueError(f"Unsupported Spider 2.0 split: {split}")
        
        if not os.path.exists(jsonl_path):
            raise FileNotFoundError(f"Spider 2.0 file not found: {jsonl_path}")
        
        data = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data.append(json.loads(line))
        
        logger.info(f"Loaded {len(data)} samples from {jsonl_path}")
        return data
    
    def _parse_samples(
        self,
        raw_data: list[dict],
        schemas: dict[str, SchemaInfo]
    ) -> list[Sample]:
        """Parse Spider 2.0 data into Sample objects."""
        samples = []
        split = self.config.get("data_loader", {}).get("spider2", {}).get("split", "lite")
        supported_backends = self.config.get("data_loader", {}).get("spider2", {}).get("backends", ["sqlite"])
        
        examples_dir = os.path.join(self.paths["lite"], "examples")
        db_base_dir = os.path.join(self.paths["lite"], "resource", "databases")
        
        for item in raw_data:
            instance_id = item["instance_id"]
            db_id = item["db"]
            db_type = item.get("db_type", "SQLite")
            
            # Filter by supported backends (initially only SQLite)
            if db_type.lower() not in [b.lower() for b in supported_backends]:
                logger.debug(f"Skipping non-supported backend: {instance_id} ({db_type})")
                continue
            
            # Get schema
            schema = schemas.get(db_id)
            if not schema:
                logger.warning(f"Schema not found for db_id: {db_id}, skipping sample")
                continue
            
            # Load gold SQL from separate file
            # instance_id format: "local/001" -> "local_001.sql"
            sql_filename = instance_id.replace("/", "_") + ".sql"
            sql_path = os.path.join(examples_dir, sql_filename)
            
            if not os.path.exists(sql_path):
                logger.warning(f"Gold SQL file not found: {sql_path}, skipping sample")
                continue
            
            with open(sql_path, "r", encoding="utf-8") as f:
                gold_sql = f.read().strip()
            
            # Build question (combine question, knowledge, and evidence)
            question = item["question"]
            external_knowledge = item.get("external_knowledge", "")
            evidence = item.get("evidence", "")
            
            question_parts = [f"Question: {question}"]
            if external_knowledge and external_knowledge.strip():
                question_parts.append(f"Knowledge: {external_knowledge}")
            if evidence and evidence.strip():
                question_parts.append(f"Hint: {evidence}")
            
            question = "\n".join(question_parts)
            
            # Construct database path
            db_path = os.path.join(db_base_dir, db_id, f"{db_id}.sqlite")
            
            sample = Sample(
                dataset="spider2",
                sample_id=instance_id,
                db_id=db_id,
                question=question,
                gold_sql=gold_sql,
                schema=schema,
                db_path=db_path,
                difficulty=None,  # Spider 2.0 doesn't have difficulty labels
                metadata={
                    "db_type": db_type,
                    "original_question": item["question"],
                    "external_knowledge": external_knowledge,
                    "evidence": evidence
                }
            )
            samples.append(sample)
        
        logger.info(f"Created {len(samples)} samples (filtered from {len(raw_data)})")
        return samples
    
    def _load_schemas(self) -> dict[str, SchemaInfo]:
        """Load Spider 2.0 schemas."""
        split = self.config.get("data_loader", {}).get("spider2", {}).get("split", "lite")
        
        if split == "lite":
            tables_path = os.path.join(self.paths["lite"], "tables.json")
        else:
            raise ValueError(f"Unsupported Spider 2.0 split: {split}")
        
        if not os.path.exists(tables_path):
            raise FileNotFoundError(f"Spider 2.0 schema file not found: {tables_path}")
        
        return self.schema_parser.parse(tables_path)
