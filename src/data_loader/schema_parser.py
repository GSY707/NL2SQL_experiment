"""
Schema Parser

Parses database schema information from tables.json files.
"""

import json
import logging
from typing import Dict

from .models import SchemaInfo, TableInfo, ColumnInfo

logger = logging.getLogger(__name__)


class SchemaParser:
    """Parses schema information from tables.json format files."""
    
    def parse(self, tables_path: str) -> dict[str, SchemaInfo]:
        """
        Parse schemas from a tables.json file.
        
        Args:
            tables_path: Path to tables.json file
            
        Returns:
            Dictionary mapping db_id to SchemaInfo
        """
        with open(tables_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        schemas = {}
        for db_entry in data:
            db_id = db_entry["db_id"]
            schema = self._parse_single_schema(db_entry)
            schemas[db_id] = schema
            
        logger.info(f"Loaded {len(schemas)} schemas from {tables_path}")
        return schemas
    
    def _parse_single_schema(self, db_entry: dict) -> SchemaInfo:
        """Parse a single database schema."""
        db_id = db_entry["db_id"]
        table_names = db_entry["table_names_original"]
        column_names = db_entry["column_names_original"]
        column_types = db_entry["column_types"]
        primary_keys_raw = db_entry.get("primary_keys", [])
        # Handle composite primary keys (lists within the list)
        primary_keys = set()
        for pk in primary_keys_raw:
            if isinstance(pk, list):
                primary_keys.update(pk)
            else:
                primary_keys.add(pk)
        foreign_keys_raw = db_entry.get("foreign_keys", [])
        
        # Parse column descriptions if available (BIRD)
        column_descriptions = {}
        if "column_descriptions" in db_entry:
            for col_name, desc in db_entry["column_descriptions"]:
                column_descriptions[col_name] = desc
        
        # Build tables
        tables = []
        table_columns = {}  # table_idx -> list of ColumnInfo
        
        # First pass: group columns by table
        for col_idx, (table_idx, col_name) in enumerate(column_names):
            if table_idx == -1:  # Special case: "*" column
                continue
                
            col_type = column_types[col_idx] if col_idx < len(column_types) else "text"
            is_pk = col_idx in primary_keys
            description = column_descriptions.get(col_name)
            
            col_info = ColumnInfo(
                column_name=col_name,
                column_type=col_type,
                is_primary_key=is_pk,
                description=description
            )
            
            if table_idx not in table_columns:
                table_columns[table_idx] = []
            table_columns[table_idx].append(col_info)
        
        # Second pass: create tables
        for table_idx, table_name in enumerate(table_names):
            columns = table_columns.get(table_idx, [])
            table_info = TableInfo(
                table_name=table_name,
                columns=columns
            )
            tables.append(table_info)
        
        # Parse foreign keys
        foreign_keys = []
        for fk in foreign_keys_raw:
            col1_idx, col2_idx = fk
            if col1_idx < len(column_names) and col2_idx < len(column_names):
                table1_idx, col1_name = column_names[col1_idx]
                table2_idx, col2_name = column_names[col2_idx]
                
                if table1_idx >= 0 and table2_idx >= 0:
                    table1_name = table_names[table1_idx]
                    table2_name = table_names[table2_idx]
                    foreign_keys.append((table1_name, col1_name, table2_name, col2_name))
        
        return SchemaInfo(
            db_id=db_id,
            tables=tables,
            foreign_keys=foreign_keys
        )
