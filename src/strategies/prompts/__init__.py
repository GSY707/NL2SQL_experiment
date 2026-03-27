"""Strategy-specific prompt builders, split from the monolithic PromptBuilder."""

from .baseline import BaselinePrompts
from .correction import CorrectionPrompts
from .workflow import WorkflowPrompts
from .agent import AgentPrompts
from .multi_role import MultiRolePrompts

__all__ = [
    "BaselinePrompts",
    "CorrectionPrompts",
    "WorkflowPrompts",
    "AgentPrompts",
    "MultiRolePrompts",
]
