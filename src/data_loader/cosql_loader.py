"""
CoSQL Dataset Loader

Loads data from the CoSQL dataset (multi-turn conversations).
"""

import json
import logging
import os
from typing import Any

from .base import BaseDataLoader
from .models import Sample, SchemaInfo

logger = logging.getLogger(__name__)


class CoSQLLoader(BaseDataLoader):
    """Loader for CoSQL dataset."""
    
    def _get_dataset_name(self) -> str:
        return "cosql"
    
    def _load_raw_data(self) -> list[dict]:
        """Load CoSQL JSON data."""
        split = self.config.get("data_loader", {}).get("cosql", {}).get("split", "dev")
        json_path = self.paths.get(split)
        
        if not json_path or not os.path.exists(json_path):
            raise FileNotFoundError(f"CoSQL {split} file not found: {json_path}")
        
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        logger.info(f"Loaded {len(data)} interactions from {json_path}")
        return data
    
    def _parse_samples(
        self,
        raw_data: list[dict],
        schemas: dict[str, SchemaInfo]
    ) -> list[Sample]:
        """
        Parse CoSQL data into Sample objects.
        Each turn in a conversation becomes a separate sample.
        """
        samples = []
        split = self.config.get("data_loader", {}).get("cosql", {}).get("split", "dev")
        
        for interaction_idx, interaction in enumerate(raw_data):
            db_id = interaction["database_id"]
            
            # Get schema
            schema = schemas.get(db_id)
            if not schema:
                logger.warning(f"Schema not found for db_id: {db_id}, skipping interaction")
                continue
            
            # Construct database path
            db_path = os.path.join(
                self.paths["database"],
                db_id,
                f"{db_id}.sqlite"
            )
            
            # Process each turn in the interaction
            turns = interaction["interaction"]
            conversation_history = []
            
            for turn_idx, turn in enumerate(turns):
                question = turn["utterance"]
                gold_sql = turn["query"]
                
                # Create sample for this turn
                sample = Sample(
                    dataset="cosql",
                    sample_id=f"cosql_{split}_{interaction_idx}_turn_{turn_idx}",
                    db_id=db_id,
                    question=question,
                    gold_sql=gold_sql,
                    schema=schema,
                    db_path=db_path,
                    difficulty=None,  # CoSQL doesn't have difficulty labels
                    conversation_history=conversation_history.copy() if conversation_history else None,
                    interaction_id=f"cosql_{split}_{interaction_idx}",
                    turn_index=turn_idx
                )
                samples.append(sample)
                
                # Update conversation history for next turn
                conversation_history.extend([
                    {"role": "user", "content": question},
                    {"role": "assistant", "content": gold_sql}
                ])
        
        logger.info(f"Created {len(samples)} turn samples from {len(raw_data)} interactions")
        return samples
