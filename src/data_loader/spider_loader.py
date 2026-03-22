"""
Spider Dataset Loader

Loads data from the Spider dataset.
"""

import importlib.util
import json
import logging
import os
import sys
from typing import Any

from .base import BaseDataLoader
from .models import Sample, SchemaInfo

logger = logging.getLogger(__name__)


class SpiderLoader(BaseDataLoader):
    """Loader for Spider dataset."""
    
    def _get_dataset_name(self) -> str:
        return "spider"
    
    def _load_raw_data(self) -> list[dict]:
        """Load Spider JSON data."""
        split = self.config.get("data_loader", {}).get("spider", {}).get("split", "dev")
        json_path = self.paths.get(split)
        
        if not json_path or not os.path.exists(json_path):
            raise FileNotFoundError(f"Spider {split} file not found: {json_path}")
        
        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        logger.info(f"Loaded {len(data)} samples from {json_path}")
        return data
    
    def _parse_samples(
        self,
        raw_data: list[dict],
        schemas: dict[str, SchemaInfo]
    ) -> list[Sample]:
        """Parse Spider data into Sample objects."""
        samples = []
        split = self.config.get("data_loader", {}).get("spider", {}).get("split", "dev")
        
        # Import Spider evaluation module for difficulty calculation
        try:
            eval_path = os.path.join(
                os.path.dirname(os.path.dirname(__file__)),
                "evaluation",
                "spider"
            )
            if eval_path not in sys.path:
                sys.path.insert(0, eval_path)
            
            # Use importlib to load evaluation.py by file path
            spec = importlib.util.spec_from_file_location(
                "spider_evaluation_for_loader",
                os.path.join(eval_path, "evaluation.py")
            )
            eval_module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(eval_module)
            SpiderEvaluator = eval_module.Evaluator
            
            # Load process_sql module as well
            ps_spec = importlib.util.spec_from_file_location(
                "process_sql_for_loader",
                os.path.join(eval_path, "process_sql.py")
            )
            ps_module = importlib.util.module_from_spec(ps_spec)
            ps_spec.loader.exec_module(ps_module)
            get_sql = ps_module.get_sql
            Schema = ps_module.Schema
            
            evaluator = SpiderEvaluator()
            has_evaluator = True
        except Exception as e:
            logger.warning(f"Failed to load Spider evaluator: {e}. Difficulty will not be calculated.")
            has_evaluator = False
        
        for idx, item in enumerate(raw_data):
            db_id = item["db_id"]
            question = item["question"]
            gold_sql = item["query"]
            
            # Get schema
            schema = schemas.get(db_id)
            if not schema:
                logger.warning(f"Schema not found for db_id: {db_id}, skipping sample")
                continue
            
            # Calculate difficulty
            difficulty = None
            if has_evaluator:
                try:
                    # Build schema dict from already-loaded SchemaInfo to avoid
                    # dependency on SQLite database files being present on disk.
                    schema_dict = {
                        table.table_name.lower(): [
                            col.column_name.lower() for col in table.columns
                        ]
                        for table in schema.tables
                    }
                    schema_obj = Schema(schema_dict)
                    sql_dict = get_sql(schema_obj, gold_sql)
                    difficulty = evaluator.eval_hardness(sql_dict)
                except Exception as e:
                    logger.warning(f"Failed to calculate difficulty for {db_id}: {e}")
                    difficulty = None
            
            # Construct database path
            db_path = os.path.join(
                self.paths["database"],
                db_id,
                f"{db_id}.sqlite"
            )
            
            sample = Sample(
                dataset="spider",
                sample_id=f"spider_{split}_{idx}",
                db_id=db_id,
                question=question,
                gold_sql=gold_sql,
                schema=schema,
                db_path=db_path,
                difficulty=difficulty
            )
            samples.append(sample)
        
        return samples
