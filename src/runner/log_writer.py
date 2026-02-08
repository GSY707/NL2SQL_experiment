"""
Log Writer

Handles writing experiment logs to JSONL files.
"""

import json
import logging
import os
from datetime import datetime
from typing import Any

logger = logging.getLogger(__name__)


class LogWriter:
    """Writes experiment logs to JSONL format."""
    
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
        model: str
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
        Read completed sample IDs from log file.
        
        Args:
            log_path: Path to log file
            
        Returns:
            Set of completed sample IDs
        """
        if not os.path.exists(log_path):
            return set()
        
        completed = {}  # sample_id -> line_number
        with open(log_path, "r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    sample_id = record.get("sample_id")
                    if sample_id:
                        completed[sample_id] = line_no
                except json.JSONDecodeError as e:
                    logger.warning(f"Corrupted line {line_no} in {log_path}: {e}")
                    continue
        
        return set(completed.keys())
