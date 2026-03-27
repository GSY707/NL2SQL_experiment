"""
Strategy Execution Models

Data models for strategy execution.
"""

from dataclasses import dataclass, field
from typing import Any, Optional


@dataclass
class StrategyMetrics:
    """Metrics for a strategy execution."""
    total_input_tokens: int = 0
    total_output_tokens: int = 0
    total_thinking_tokens: int = 0
    api_calls: int = 0
    execution_time_ms: int = 0
    retry_count: int = 0


@dataclass
class StrategyResult:
    """Result of strategy execution."""
    sample_id: str
    predicted_sql: Optional[str]
    status: str  # "success", "error", "timeout", "max_retries"
    error_message: Optional[str] = None
    metrics: StrategyMetrics = field(default_factory=StrategyMetrics)
    intermediate_outputs: dict[str, Any] = field(default_factory=dict)
