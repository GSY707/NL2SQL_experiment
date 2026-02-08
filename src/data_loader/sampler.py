"""
Sampler

Provides sampling functionality for datasets.
"""

import logging
import random
from typing import Optional

from .models import Sample

logger = logging.getLogger(__name__)


class Sampler:
    """Samples from a list of samples based on configuration."""
    
    def __init__(self, config: dict):
        """
        Initialize sampler.
        
        Args:
            config: Sampling configuration
        """
        self.config = config
        self.seed = config.get("seed", 42)
        random.seed(self.seed)
    
    def sample(self, samples: list[Sample]) -> list[Sample]:
        """
        Sample from samples based on configuration.
        
        Args:
            samples: List of samples to sample from
            
        Returns:
            Sampled list of samples
        """
        if not self.config.get("enabled", True):
            return samples
        
        n_per_difficulty = self.config.get("n_per_difficulty")
        difficulties_filter = self.config.get("difficulties")
        
        # Filter by difficulties if specified
        if difficulties_filter:
            samples = [s for s in samples if s.difficulty in difficulties_filter]
            logger.info(f"Filtered to {len(samples)} samples with difficulties: {difficulties_filter}")
        
        # Sample by difficulty if n_per_difficulty is specified
        if n_per_difficulty:
            samples = self._sample_by_difficulty(samples, n_per_difficulty)
        
        return samples
    
    def _sample_by_difficulty(
        self,
        samples: list[Sample],
        n_per_difficulty: int
    ) -> list[Sample]:
        """
        Sample n samples per difficulty level.
        
        Args:
            samples: List of samples
            n_per_difficulty: Number of samples per difficulty
            
        Returns:
            Sampled list
        """
        # Group by difficulty
        by_difficulty = {}
        for sample in samples:
            difficulty = sample.difficulty if sample.difficulty else "unknown"
            if difficulty not in by_difficulty:
                by_difficulty[difficulty] = []
            by_difficulty[difficulty].append(sample)
        
        # Sample from each group
        sampled = []
        for difficulty, group in by_difficulty.items():
            if len(group) <= n_per_difficulty:
                sampled.extend(group)
                logger.info(f"Difficulty '{difficulty}': using all {len(group)} samples")
            else:
                sample_group = random.sample(group, n_per_difficulty)
                sampled.extend(sample_group)
                logger.info(f"Difficulty '{difficulty}': sampled {n_per_difficulty}/{len(group)} samples")
        
        return sampled
