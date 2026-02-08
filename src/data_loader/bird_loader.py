"""
BIRD Dataset Loader

Loads data from the BIRD dataset.
"""

import json
import logging
import os
from typing import Any

from .base import BaseDataLoader
from .models import Sample, SchemaInfo

logger = logging.getLogger(__name__)


class BIRDLoader(BaseDataLoader):
    """Loader for BIRD dataset."""
    
    def _get_dataset_name(self) -> str:
        return "bird"
    
    def _load_raw_data(self) -> list[dict]:
        """Load BIRD JSON data."""
        split = self.config.get("data_loader", {}).get("bird", {}).get("split", "dev")
        
        # BIRD uses different path structure
        if split == "dev":
            json_path = self.paths.get("dev_json")
        else:
            json_path = self.paths.get("train_json")
        
        if not json_path or not os.path.exists(json_path):
            raise FileNotFoundError(f"BIRD {split} file not found: {json_path}")
        
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        logger.info(f"Loaded {len(data)} samples from {json_path}")
        return data
    
    def _parse_samples(
        self,
        raw_data: list[dict],
        schemas: dict[str, SchemaInfo]
    ) -> list[Sample]:
        """Parse BIRD data into Sample objects."""
        samples = []
        split = self.config.get("data_loader", {}).get("bird", {}).get("split", "dev")
        
        # Determine database directory
        if split == "dev":
            db_base_dir = self.paths.get("dev_db")
        else:
            db_base_dir = self.paths.get("train_db")
        
        for idx, item in enumerate(raw_data):
            db_id = item["db_id"]
            
            # Get schema
            schema = schemas.get(db_id)
            if not schema:
                logger.warning(f"Schema not found for db_id: {db_id}, skipping sample")
                continue
            
            # Build question (combine question and evidence if present)
            question = item["question"]
            evidence = item.get("evidence", "")
            if evidence and evidence.strip():
                question = f"Question: {question}\nHint: {evidence}"
            
            gold_sql = item["SQL"]
            
            # Map BIRD difficulty to standard format
            bird_difficulty = item.get("difficulty", "simple")
            difficulty_map = {
                "simple": "easy",
                "moderate": "medium",
                "challenging": "hard"
            }
            difficulty = difficulty_map.get(bird_difficulty, bird_difficulty)
            
            # Construct database path
            db_path = os.path.join(
                db_base_dir,
                db_id,
                f"{db_id}.sqlite"
            )
            
            sample = Sample(
                dataset="bird",
                sample_id=f"bird_{split}_{idx}",
                db_id=db_id,
                question=question,
                gold_sql=gold_sql,
                schema=schema,
                db_path=db_path,
                difficulty=difficulty,
                metadata={"original_question": item["question"], "evidence": evidence}
            )
            samples.append(sample)
        
        return samples
    
    def _load_schemas(self) -> dict[str, SchemaInfo]:
        """Load BIRD schemas."""
        split = self.config.get("data_loader", {}).get("bird", {}).get("split", "dev")
        
        # BIRD has separate schema files for train/dev
        if split == "dev":
            tables_path = os.path.join(self.paths["dev_root"], "dev_tables.json")
        else:
            tables_path = os.path.join(self.paths["train_root"], "train_tables.json")
        
        if not os.path.exists(tables_path):
            raise FileNotFoundError(f"BIRD schema file not found: {tables_path}")
        
        return self.schema_parser.parse(tables_path)
