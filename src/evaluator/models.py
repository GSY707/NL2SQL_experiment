"""
Evaluation Models

Data models for evaluation.
"""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class EvalResult:
    """Result of evaluating a single sample."""
    sample_id: str
    execution_match: bool
    exact_match: Optional[bool] = None
    error: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvaluationSummary:
    """Summary of evaluation results."""
    dataset: str
    strategy: str
    model: str
    total_samples: int
    evaluated_samples: int
    execution_accuracy: float
    exact_match_accuracy: Optional[float] = None
    by_difficulty: dict[str, dict[str, Any]] = field(default_factory=dict)
    errors: list[str] = field(default_factory=list)
