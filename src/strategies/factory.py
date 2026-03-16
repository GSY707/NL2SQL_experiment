"""
Strategy Factory

Factory for creating strategy executors.
"""

import logging
from typing import Any

from .base import BaseStrategyExecutor
from .baseline_direct import DirectBaseline
from .baseline_fewshot import FewShotBaseline
from .self_correction import SelfCorrectionStrategy
from .fewshot_pro import FewShotProStrategy
from .workflow import WorkflowStrategy
from .agent import AgentStrategy
from .agent_multi_role import MultiRoleAgentStrategy
from .vanna_strategy import VannaStrategy

logger = logging.getLogger(__name__)


class StrategyFactory:
    """Factory for creating strategy executors."""

    STRATEGIES = {
        "baseline_direct": DirectBaseline,
        "baseline_fewshot": FewShotBaseline,
        "self_correction": SelfCorrectionStrategy,
        "baseline_fewshot_pro": FewShotProStrategy,
        "workflow": WorkflowStrategy,
        "agent_heuristic": AgentStrategy,
        "agent_multi_role": MultiRoleAgentStrategy,
        "framework_vanna": VannaStrategy,
    }

    @staticmethod
    def create_strategy(
        strategy_name: str,
        config: dict[str, Any]
    ) -> BaseStrategyExecutor:
        """
        Create a strategy executor.

        Args:
            strategy_name: Name of strategy
            config: Global configuration

        Returns:
            Strategy executor instance
        """
        strategy_class = StrategyFactory.STRATEGIES.get(strategy_name)
        if not strategy_class:
            raise ValueError(
                f"Unknown strategy: {strategy_name}. "
                f"Supported strategies: {list(StrategyFactory.STRATEGIES.keys())}"
            )

        return strategy_class(config)

    @staticmethod
    def list_strategies() -> list[str]:
        """Get list of available strategies."""
        return list(StrategyFactory.STRATEGIES.keys())

