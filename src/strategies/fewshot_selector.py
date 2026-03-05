"""
Few-Shot Example Selector

Loads and selects few-shot examples from a YAML configuration file.
"""

import os
import random
import logging
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

# Default path relative to project root
DEFAULT_EXAMPLES_PATH = "config/fewshot_examples.yaml"


class FewShotExampleSelector:
    """Selects few-shot examples from a YAML config file."""

    def __init__(self, examples_path: Optional[str] = None):
        """
        Initialize selector.

        Args:
            examples_path: Path to fewshot_examples.yaml.
                           If None, attempts to find the file relative to the
                           project root (two levels up from this file).
        """
        if examples_path is None:
            base_dir = os.path.dirname(os.path.abspath(__file__))
            project_root = os.path.join(base_dir, "../../")
            examples_path = os.path.join(project_root, DEFAULT_EXAMPLES_PATH)

        self.examples_path = examples_path
        self.examples: dict = {}

        if os.path.exists(examples_path):
            with open(examples_path, "r", encoding="utf-8") as f:
                self.examples = yaml.safe_load(f) or {}
            logger.debug(f"Loaded few-shot examples from {examples_path}")
        else:
            logger.warning(f"Few-shot examples file not found: {examples_path}")

    def select(
        self,
        dataset: str,
        difficulty: Optional[str] = None,
        n: int = 3,
        seed: Optional[int] = None,
    ) -> list[dict]:
        """
        Select few-shot examples for a dataset and optional difficulty.

        Selection strategy:
        1. If difficulty is known and that bucket has examples, prefer them.
        2. Otherwise fall back to all examples for the dataset.
        3. Return up to *n* examples (sampled without replacement).

        Args:
            dataset: Dataset name ("spider", "bird", "cosql", "spider2").
            difficulty: Optional difficulty level.
            n: Maximum number of examples to return.
            seed: Optional random seed for reproducibility.

        Returns:
            List of example dicts with "question" and "sql" keys.
        """
        dataset_examples: dict = self.examples.get(dataset, {})

        if not dataset_examples:
            logger.warning(f"No few-shot examples found for dataset '{dataset}'")
            return []

        # Pick from matching difficulty bucket first, then fall back to all
        candidates: list[dict] = []
        if difficulty and difficulty in dataset_examples:
            candidates = list(dataset_examples[difficulty])

        if not candidates:
            for diff_examples in dataset_examples.values():
                candidates.extend(diff_examples)

        if not candidates:
            return []

        rng = random.Random(seed)
        return rng.sample(candidates, min(n, len(candidates)))

    def format_examples(self, examples: list[dict]) -> str:
        """
        Format examples into a human-readable prompt block.

        Args:
            examples: List of example dicts.

        Returns:
            Formatted string with numbered examples.
        """
        lines: list[str] = []
        for idx, ex in enumerate(examples, 1):
            lines.append(f"Example {idx}:")
            lines.append(f"Question: {ex['question']}")
            lines.append(f"SQL: {ex['sql']}")
            lines.append("")
        return "\n".join(lines)
