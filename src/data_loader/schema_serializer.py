"""
Schema Serializer

Serializes database schema into text format suitable for LLM prompts.
"""

import logging
from typing import Optional

import tiktoken

from .models import SchemaInfo, TableInfo

logger = logging.getLogger(__name__)


class SchemaSerializer:
    """Serializes database schemas into various text formats."""
    
    def __init__(self, format: str = "create_table"):
        """
        Initialize serializer.
        
        Args:
            format: Serialization format - "create_table", "compact", or "detailed"
        """
        self.format = format
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except Exception as e:
            logger.warning(f"Failed to load tiktoken encoder: {e}. Token counting disabled.")
            self.tokenizer = None
    
    def serialize(self, schema: SchemaInfo) -> str:
        """
        Serialize schema to text.
        
        Args:
            schema: Schema to serialize
            
        Returns:
            Serialized schema text
        """
        if self.format == "create_table":
            return self._serialize_create_table(schema)
        elif self.format == "compact":
            return self._serialize_compact(schema)
        elif self.format == "detailed":
            return self._serialize_detailed(schema)
        else:
            raise ValueError(f"Unknown format: {self.format}")
    
    def _serialize_create_table(self, schema: SchemaInfo) -> str:
        """Serialize as CREATE TABLE statements."""
        lines = []
        for table in schema.tables:
            lines.append(f"CREATE TABLE {table.table_name} (")
            col_lines = []
            
            for col in table.columns:
                col_def = f"    {col.column_name} {col.column_type.upper()}"
                if col.is_primary_key:
                    col_def += " PRIMARY KEY"
                if col.description:
                    col_def += f"  -- {col.description}"
                col_lines.append(col_def)
            
            # Add foreign keys
            for (t1, c1, t2, c2) in schema.foreign_keys:
                if t1 == table.table_name:
                    col_lines.append(f"    FOREIGN KEY ({c1}) REFERENCES {t2}({c2})")
            
            lines.append(",\n".join(col_lines))
            lines.append(");")
            lines.append("")
        
        return "\n".join(lines)
    
    def _serialize_compact(self, schema: SchemaInfo) -> str:
        """Serialize in compact format."""
        lines = []
        
        # Build foreign key lookup
        fk_map = {}  # (table, column) -> (ref_table, ref_column)
        for (t1, c1, t2, c2) in schema.foreign_keys:
            fk_map[(t1, c1)] = (t2, c2)
        
        for table in schema.tables:
            cols = []
            for col in table.columns:
                col_str = col.column_name
                if col.is_primary_key:
                    col_str += "*"
                # Check for foreign key
                if (table.table_name, col.column_name) in fk_map:
                    ref_table, ref_col = fk_map[(table.table_name, col.column_name)]
                    col_str += f"->{ref_table}.{ref_col}"
                cols.append(col_str)
            lines.append(f"{table.table_name}({', '.join(cols)})")
        
        return "\n".join(lines)
    
    def _serialize_detailed(self, schema: SchemaInfo) -> str:
        """Serialize in detailed format."""
        lines = [f"Database: {schema.db_id}", ""]
        
        for table in schema.tables:
            lines.append(f"Table: {table.table_name}")
            for col in table.columns:
                col_str = f"  - {col.column_name} ({col.column_type.upper()}"
                if col.is_primary_key:
                    col_str += ", PRIMARY KEY"
                col_str += ")"
                
                # Check for foreign key
                for (t1, c1, t2, c2) in schema.foreign_keys:
                    if t1 == table.table_name and c1 == col.column_name:
                        col_str += f" → FOREIGN KEY to {t2}.{c2}"
                        break
                
                if col.description:
                    col_str += f"\n    Description: {col.description}"
                
                lines.append(col_str)
            lines.append("")
        
        return "\n".join(lines)
    
    def count_tokens(self, text: str) -> int:
        """Count tokens in text."""
        if self.tokenizer is None:
            # Fallback: estimate as ~4 chars per token
            return len(text) // 4
        return len(self.tokenizer.encode(text))
    
    def truncate_schema(
        self,
        schema: SchemaInfo,
        question: str,
        max_tokens: int
    ) -> SchemaInfo:
        """
        Truncate schema to fit within max_tokens.
        
        Args:
            schema: Schema to truncate
            question: Question text for relevance scoring
            max_tokens: Maximum number of tokens
            
        Returns:
            Truncated schema
        """
        # Calculate relevance scores for tables
        scores = {
            table.table_name: self._relevance_score(table, question)
            for table in schema.tables
        }
        
        # Sort tables by relevance
        sorted_tables = sorted(
            schema.tables,
            key=lambda t: scores[t.table_name],
            reverse=True
        )
        
        # Greedily select tables
        selected_tables = []
        selected_names = set()
        
        for table in sorted_tables:
            # Create temporary schema with current selection
            temp_schema = SchemaInfo(
                db_id=schema.db_id,
                tables=selected_tables + [table],
                foreign_keys=schema.foreign_keys
            )
            text = self.serialize(temp_schema)
            
            if self.count_tokens(text) > max_tokens:
                break
            
            selected_tables.append(table)
            selected_names.add(table.table_name)
        
        # Add tables referenced by foreign keys
        added = True
        while added:
            added = False
            for (t1, c1, t2, c2) in schema.foreign_keys:
                if t1 in selected_names and t2 not in selected_names:
                    # Find and add t2
                    table = next((t for t in schema.tables if t.table_name == t2), None)
                    if table:
                        selected_tables.append(table)
                        selected_names.add(t2)
                        added = True
        
        # Filter foreign keys to only include selected tables
        filtered_fks = [
            fk for fk in schema.foreign_keys
            if fk[0] in selected_names and fk[2] in selected_names
        ]
        
        return SchemaInfo(
            db_id=schema.db_id,
            tables=selected_tables,
            foreign_keys=filtered_fks
        )
    
    def _relevance_score(self, table: TableInfo, question: str) -> float:
        """Calculate relevance score between table and question."""
        question_lower = question.lower()
        score = 0.0
        
        # Table name match
        if table.table_name.lower() in question_lower:
            score += 10.0
        
        # Column name matches
        for col in table.columns:
            if col.column_name.lower() in question_lower:
                score += 5.0
            # Column description match (BIRD)
            if col.description:
                desc_words = set(col.description.lower().split())
                question_words = set(question_lower.split())
                common_words = desc_words & question_words
                score += len(common_words) * 0.5
        
        return score
