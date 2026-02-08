"""
Data Loader Factory

Factory for creating appropriate data loaders.
"""

import logging
from typing import Any

from .base import BaseDataLoader
from .spider_loader import SpiderLoader
from .bird_loader import BIRDLoader
from .cosql_loader import CoSQLLoader
from .spider2_loader import Spider2Loader
from .sampler import Sampler
from .models import DatasetBundle

logger = logging.getLogger(__name__)


class DataLoaderFactory:
    """Factory for creating data loaders."""
    
    LOADERS = {
        "spider": SpiderLoader,
        "bird": BIRDLoader,
        "cosql": CoSQLLoader,
        "spider2": Spider2Loader,
    }
    
    @staticmethod
    def create_loader(
        dataset_name: str,
        paths: dict[str, Any],
        config: dict[str, Any]
    ) -> BaseDataLoader:
        """
        Create a data loader for the specified dataset.
        
        Args:
            dataset_name: Name of dataset ("spider", "bird", "cosql", "spider2")
            paths: Path configuration
            config: Global configuration
            
        Returns:
            Appropriate data loader instance
        """
        loader_class = DataLoaderFactory.LOADERS.get(dataset_name.lower())
        if not loader_class:
            raise ValueError(
                f"Unknown dataset: {dataset_name}. "
                f"Supported datasets: {list(DataLoaderFactory.LOADERS.keys())}"
            )
        
        # Get dataset-specific paths
        dataset_paths = paths.get("data", {}).get(dataset_name.lower(), {})
        
        return loader_class(dataset_paths, config)
    
    @staticmethod
    def load_dataset(
        dataset_name: str,
        paths: dict[str, Any],
        config: dict[str, Any],
        apply_sampling: bool = True
    ) -> DatasetBundle:
        """
        Load a complete dataset with optional sampling.
        
        Args:
            dataset_name: Name of dataset
            paths: Path configuration
            config: Global configuration
            apply_sampling: Whether to apply sampling
            
        Returns:
            Loaded DatasetBundle
        """
        logger.info(f"Loading dataset: {dataset_name}")
        
        # Create and use loader
        loader = DataLoaderFactory.create_loader(dataset_name, paths, config)
        bundle = loader.load()
        
        # Apply sampling if requested
        if apply_sampling:
            sampling_config = config.get("sampling", {})
            if sampling_config.get("enabled", True):
                sampler = Sampler(sampling_config)
                bundle.samples = sampler.sample(bundle.samples)
                logger.info(f"After sampling: {len(bundle.samples)} samples")
        
        return bundle
