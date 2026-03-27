"""
Prompt Builder — thin dispatcher.

Delegates to strategy-specific builders in the ``prompts/`` sub-package while
keeping the original ``PromptBuilder`` class as the public API so that every
import of ``from src.strategies.prompt_builder import PromptBuilder`` continues
to work unchanged.
"""

from .prompts.baseline import BaselinePrompts
from .prompts.correction import CorrectionPrompts
from .prompts.workflow import WorkflowPrompts
from .prompts.agent import AgentPrompts
from .prompts.multi_role import MultiRolePrompts


class PromptBuilder:
    """Builds prompts for LLM queries — delegates to strategy-specific modules."""

    # Baseline
    build_direct_prompt = staticmethod(BaselinePrompts.build_direct_prompt)
    build_fewshot_prompt = staticmethod(BaselinePrompts.build_fewshot_prompt)

    # Correction / Few-shot Pro
    build_fewshot_pro_case_generation_prompt = staticmethod(CorrectionPrompts.build_fewshot_pro_case_generation_prompt)
    build_fewshot_pro_prompt = staticmethod(CorrectionPrompts.build_fewshot_pro_prompt)
    build_self_correction_prompt = staticmethod(CorrectionPrompts.build_self_correction_prompt)

    # Workflow (3 phases)
    build_workflow_phase1_prompt = staticmethod(WorkflowPrompts.build_workflow_phase1_prompt)
    build_workflow_phase2_prompt = staticmethod(WorkflowPrompts.build_workflow_phase2_prompt)
    build_workflow_phase3_prompt = staticmethod(WorkflowPrompts.build_workflow_phase3_prompt)

    # Agent heuristic
    build_agent_initial_prompt = staticmethod(AgentPrompts.build_agent_initial_prompt)
    build_agent_tool_result_prompt = staticmethod(AgentPrompts.build_agent_tool_result_prompt)
    build_agent_pre_final_check_prompt = staticmethod(AgentPrompts.build_agent_pre_final_check_prompt)
    build_agent_reflection_prompt = staticmethod(AgentPrompts.build_agent_reflection_prompt)
    build_agent_force_terminal_prompt = staticmethod(AgentPrompts.build_agent_force_terminal_prompt)

    # Multi-role agent
    build_multi_role_selector_prompt = staticmethod(MultiRolePrompts.build_multi_role_selector_prompt)
    build_multi_role_decomposer_prompt = staticmethod(MultiRolePrompts.build_multi_role_decomposer_prompt)
    build_multi_role_refiner_initial_prompt = staticmethod(MultiRolePrompts.build_multi_role_refiner_initial_prompt)
