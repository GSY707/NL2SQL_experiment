"""
CoSQL Evaluation Adapter

Adapter for evaluating CoSQL dataset predictions using direct SQL execution.
"""

import logging
import os
import sqlite3
import threading
from typing import Any

from .base import BaseEvalAdapter
from .models import EvalResult

logger = logging.getLogger(__name__)


def _execute_sql_cosql(db_path: str, sql: str, timeout: int = 30):
    """Execute SQL on a database and return results with timeout protection."""
    result_container = {"result": None, "error": None}
    
    def _run():
        try:
            conn = sqlite3.connect(db_path)
            conn.execute(f"PRAGMA busy_timeout = {timeout * 1000}")
            cursor = conn.cursor()
            cursor.execute(sql)
            result_container["result"] = cursor.fetchall()
            conn.close()
        except Exception as e:
            result_container["error"] = e
    
    thread = threading.Thread(target=_run)
    thread.start()
    thread.join(timeout=timeout)
    
    if thread.is_alive():
        raise TimeoutError(f"SQL execution timed out after {timeout}s")
    if result_container["error"]:
        raise result_container["error"]
    return result_container["result"]


class CoSQLAdapter(BaseEvalAdapter):
    """Evaluation adapter for CoSQL dataset."""
    
    def __init__(self, path_config: dict[str, Any]):
        super().__init__(path_config)
        self.db_dir = path_config.get("database", "")
        logger.info("CoSQL evaluator initialized (execution-based)")
    
    def get_dataset_name(self) -> str:
        return "cosql"
    
    def evaluate_single(
        self,
        pred_sql: str,
        gold_sql: str,
        db_id: str,
        db_path: str,
        **kwargs
    ) -> EvalResult:
        """Evaluate a single CoSQL prediction via execution comparison."""
        sample_id = kwargs.get("sample_id", "unknown")
        
        try:
            # Determine database path
            if not db_path or not os.path.exists(db_path):
                db_path = os.path.join(self.db_dir, db_id, f"{db_id}.sqlite")
            
            if not os.path.exists(db_path):
                return EvalResult(
                    sample_id=sample_id,
                    execution_match=False,
                    exact_match=False,
                    error=f"Database not found: {db_path}"
                )
            
            # Execute gold SQL
            gold_result = _execute_sql_cosql(db_path, gold_sql)
            
            # Execute predicted SQL
            try:
                pred_result = _execute_sql_cosql(db_path, pred_sql)
            except Exception as e:
                return EvalResult(
                    sample_id=sample_id,
                    execution_match=False,
                    exact_match=False,
                    error=f"Predicted SQL execution error: {e}"
                )
            
            # Compare results (order-insensitive)
            execution_match = set(gold_result) == set(pred_result)
            exact_match = pred_sql.strip().lower() == gold_sql.strip().lower()
            
            return EvalResult(
                sample_id=sample_id,
                execution_match=execution_match,
                exact_match=exact_match
            )
            
        except Exception as e:
            logger.error(f"Evaluation error for {sample_id}: {e}")
            return EvalResult(
                sample_id=sample_id,
                execution_match=False,
                error=str(e)
            )
