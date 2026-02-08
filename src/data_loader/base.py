"""
Base Data Loader

Abstract base class for all dataset loaders.
"""

import logging
from abc import ABC, abstractmethod
from typing import Any

from .models import DatasetBundle, Sample, SchemaInfo
from .schema_parser import SchemaParser
from .validation import validate_sample

logger = logging.getLogger(__name__)


class BaseDataLoader(ABC):
    """Abstract base class for dataset loaders."""
    
    def __init__(self, paths: dict[str, str], config: dict[str, Any]):
        """
        Initialize loader.
        
        Args:
            paths: Path configuration for this dataset
            config: Global configuration
        """
        self.paths = paths
        self.config = config
        self.schema_parser = SchemaParser()
        self.dataset_name = self._get_dataset_name()
    
    @abstractmethod
    def _get_dataset_name(self) -> str:
        """
        Get dataset name.
        
        Returns:
            Dataset name: "spider", "bird", "cosql", or "spider2"
        """
        pass
    
    def load(self) -> DatasetBundle:
        """
        Load dataset.
        
        Returns:
            DatasetBundle containing all loaded data
        """
        logger.info(f"Loading {self.dataset_name} dataset...")
        
        # 1. Load schemas
        schemas = self._load_schemas()
        logger.info(f"Loaded {len(schemas)} schemas")
        
        # 2. Load raw data
        raw_data = self._load_raw_data()
        
        # 3. Parse samples
        samples = self._parse_samples(raw_data, schemas)
        logger.info(f"Parsed {len(samples)} samples")
        
        # 4. Validate samples
        valid_samples = []
        for sample in samples:
            is_valid, error = validate_sample(sample)
            if is_valid:
                valid_samples.append(sample)
            else:
                logger.error(f"Invalid sample {sample.sample_id}: {error}")
        
        logger.info(f"Validated {len(valid_samples)}/{len(samples)} samples")
        
        # 5. Generate metadata
        metadata = self._generate_metadata(valid_samples)
        
        return DatasetBundle(
            dataset_name=self.dataset_name,
            samples=valid_samples,
            schemas=schemas,
            metadata=metadata
        )
    
    @abstractmethod
    def _load_raw_data(self) -> Any:
        """
        Load raw data from file.
        
        Returns:
            Raw data structure (varies by dataset)
        """
        pass
    
    @abstractmethod
    def _parse_samples(
        self,
        raw_data: Any,
        schemas: dict[str, SchemaInfo]
    ) -> list[Sample]:
        """
        Parse raw data into Sample objects.
        
        Args:
            raw_data: Raw data loaded from file
            schemas: Parsed schemas
            
        Returns:
            List of Sample objects
        """
        pass
    
    def _load_schemas(self) -> dict[str, SchemaInfo]:
        """
        Load schema information.
        
        Returns:
            Dictionary mapping db_id to SchemaInfo
        """
        tables_path = self.paths.get("tables")
        if not tables_path:
            raise ValueError(f"Missing 'tables' path for {self.dataset_name}")
        
        return self.schema_parser.parse(tables_path)
    
    def _generate_metadata(self, samples: list[Sample]) -> dict[str, Any]:
        """
        Generate metadata about the dataset.
        
        Args:
            samples: List of samples
            
        Returns:
            Metadata dictionary
        """
        metadata = {
            "total_samples": len(samples),
            "difficulty_distribution": {},
            "db_distribution": {}
        }
        
        # Count by difficulty
        for sample in samples:
            if sample.difficulty:
                difficulty = sample.difficulty
                metadata["difficulty_distribution"][difficulty] = \
                    metadata["difficulty_distribution"].get(difficulty, 0) + 1
        
        # Count by database
        for sample in samples:
            db_id = sample.db_id
            metadata["db_distribution"][db_id] = \
                metadata["db_distribution"].get(db_id, 0) + 1
        
        return metadata
