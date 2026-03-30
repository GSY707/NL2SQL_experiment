"""
Experiment Configuration

Models for experiment configuration.
"""

from dataclasses import dataclass
from typing import Optional


@dataclass
class ExperimentConfig:
    """Configuration for a single experiment."""
    dataset: str
    strategy: str
    model: str
    task_id: Optional[str] = None
    n_per_difficulty: Optional[int] = None
    difficulties: Optional[list[str]] = None
    sample_ids: Optional[list[str]] = None
    seed: int = 42
    max_retries: int = 3
    timeout_per_sample: int = 120
    resume: bool = True
    auto_evaluate: bool = True


@dataclass
class ExperimentRecord:
    """Record of a single sample execution."""
    dataset: str
    strategy: str
    model: str
    sample_id: str
    db_id: str
    question: str
    gold_sql: str
    output: dict  # Contains predicted_sql, status, error_message, metrics
    timestamp: str
