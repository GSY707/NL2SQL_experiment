"""
Log Writer

Handles writing experiment logs to JSONL files.
"""

import json
import logging
import os
import re
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)


class LogWriter:
    """Writes experiment logs to JSONL format."""

    @staticmethod
    def _sanitize_task_id(task_id: str) -> str:
        normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", task_id.strip())
        normalized = normalized.strip("-._")
        return normalized or "task"

    @staticmethod
    def _is_successful_record(record: dict[str, Any]) -> bool:
        """Return True only for records that produced a resumable SQL result."""
        output = record.get("output", {})
        status = output.get("status", record.get("status"))
        predicted_sql = output.get("predicted_sql", record.get("predicted_sql"))

        if status != "success":
            return False
        if predicted_sql is None:
            return False
        if isinstance(predicted_sql, str) and not predicted_sql.strip():
            return False
        return True
    
    def __init__(self, log_dir: str):
        """
        Initialize log writer.
        
        Args:
            log_dir: Directory for log files
        """
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
    
    def get_log_path(
        self,
        dataset: str,
        strategy: str,
        model: str,
        task_id: str | None = None,
    ) -> str:
        """
        Generate log file path.
        
        Args:
            dataset: Dataset name
            strategy: Strategy name
            model: Model name
            
        Returns:
            Log file path
        """
        if task_id:
            filename = f"{dataset}_{strategy}_{model}_task-{self._sanitize_task_id(task_id)}.jsonl"
        else:
            date_str = datetime.now().strftime("%Y%m%d")
            filename = f"{dataset}_{strategy}_{model}_{date_str}.jsonl"
        return os.path.join(self.log_dir, filename)
    
    def append(self, record: dict[str, Any], log_path: str):
        """
        Append a record to log file.
        
        Args:
            record: Record to append
            log_path: Path to log file
        """
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
    
    def read_completed_ids(self, log_path: str) -> set[str]:
        """
        Read successfully completed sample IDs from log file.
        
        Args:
            log_path: Path to log file
            
        Returns:
            Set of sample IDs with successful SQL output
        """
        if not os.path.exists(log_path):
            return set()
        
        completed = set()
        with open(log_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    sample_id = record.get("sample_id")
                    if sample_id and self._is_successful_record(record):
                        completed.add(sample_id)
                except json.JSONDecodeError as e:
                    logger.warning(f"Corrupted line {line_no} in {log_path}: {e}")
                    continue
        
        return completed
