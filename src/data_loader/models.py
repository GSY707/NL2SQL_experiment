"""
Data Models for Data Loader Module

Defines the core data structures used throughout the data loading process.
"""

from dataclasses import dataclass, field
from typing import Optional, Any


@dataclass
class ColumnInfo:
    """Information about a database column."""
    column_name: str
    column_type: str  # "text", "number", "time", "boolean", "others"
    is_primary_key: bool = False
    description: Optional[str] = None  # BIRD-specific


@dataclass
class TableInfo:
    """Information about a database table."""
    table_name: str
    columns: list[ColumnInfo]


@dataclass
class SchemaInfo:
    """Complete schema information for a database."""
    db_id: str
    tables: list[TableInfo]
    foreign_keys: list[tuple[str, str, str, str]]  # (table1, col1, table2, col2)


@dataclass
class Sample:
    """A single NL2SQL sample."""
    dataset: str  # "spider", "bird", "cosql", "spider2"
    sample_id: str
    db_id: str
    question: str
    gold_sql: str
    schema: SchemaInfo
    db_path: str
    difficulty: Optional[str] = None  # "easy", "medium", "hard", "extra" for Spider
    
    # CoSQL-specific fields
    conversation_history: Optional[list[dict[str, str]]] = None
    interaction_id: Optional[str] = None
    turn_index: Optional[int] = None
    
    # Additional metadata
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DatasetBundle:
    """Bundle containing all loaded data for a dataset."""
    dataset_name: str
    samples: list[Sample]
    schemas: dict[str, SchemaInfo]  # db_id -> SchemaInfo
    metadata: dict[str, Any] = field(default_factory=dict)
