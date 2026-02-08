"""
Base Evaluation Adapter

Abstract base class for dataset-specific evaluation adapters.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any

from .models import EvalResult

logger = logging.getLogger(__name__)


class BaseEvalAdapter(ABC):
    """Abstract base class for evaluation adapters."""
    
    def __init__(self, path_config: dict[str, Any]):
        """
        Initialize adapter.
        
        Args:
            path_config: Path configuration for this dataset
        """
        self.path_config = path_config
    
    @abstractmethod
    def evaluate_single(
        self,
        pred_sql: str,
        gold_sql: str,
        db_id: str,
        db_path: str,
        **kwargs
    ) -> EvalResult:
        """
        Evaluate a single prediction.
        
        Args:
            pred_sql: Predicted SQL
            gold_sql: Gold standard SQL
            db_id: Database ID
            db_path: Path to database file
            **kwargs: Additional dataset-specific arguments
            
        Returns:
            EvalResult
        """
        pass
    
    @abstractmethod
    def get_dataset_name(self) -> str:
        """Get dataset name."""
        pass
