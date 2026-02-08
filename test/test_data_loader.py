"""
Unit tests for Data Loader module.
"""

import pytest
from src.data_loader.models import ColumnInfo, TableInfo, SchemaInfo, Sample
from src.data_loader.schema_serializer import SchemaSerializer
from src.data_loader.validation import validate_sample


class TestDataModels:
    """Test data model classes."""
    
    def test_column_info_creation(self):
        """Test ColumnInfo creation."""
        col = ColumnInfo(
            column_name="user_id",
            column_type="number",
            is_primary_key=True
        )
        assert col.column_name == "user_id"
        assert col.column_type == "number"
        assert col.is_primary_key is True
        assert col.description is None
    
    def test_table_info_creation(self):
        """Test TableInfo creation."""
        cols = [
            ColumnInfo("id", "number", True),
            ColumnInfo("name", "text", False)
        ]
        table = TableInfo(table_name="users", columns=cols)
        assert table.table_name == "users"
        assert len(table.columns) == 2
    
    def test_schema_info_creation(self):
        """Test SchemaInfo creation."""
        cols = [ColumnInfo("id", "number", True)]
        table = TableInfo("users", cols)
        schema = SchemaInfo(
            db_id="test_db",
            tables=[table],
            foreign_keys=[]
        )
        assert schema.db_id == "test_db"
        assert len(schema.tables) == 1
        assert len(schema.foreign_keys) == 0
    
    def test_sample_creation(self):
        """Test Sample creation."""
        cols = [ColumnInfo("id", "number", True)]
        table = TableInfo("users", cols)
        schema = SchemaInfo("test_db", [table], [])
        
        sample = Sample(
            dataset="spider",
            sample_id="test_001",
            db_id="test_db",
            question="How many users?",
            gold_sql="SELECT COUNT(*) FROM users",
            schema=schema,
            db_path="/path/to/db",
            difficulty="easy"
        )
        assert sample.dataset == "spider"
        assert sample.sample_id == "test_001"
        assert sample.difficulty == "easy"
        assert sample.conversation_history is None


class TestSchemaSerializer:
    """Test SchemaSerializer."""
    
    def setup_method(self):
        """Set up test schema."""
        self.schema = SchemaInfo(
            db_id="test_db",
            tables=[
                TableInfo(
                    table_name="users",
                    columns=[
                        ColumnInfo("id", "number", True),
                        ColumnInfo("name", "text", False),
                        ColumnInfo("age", "number", False)
                    ]
                ),
                TableInfo(
                    table_name="orders",
                    columns=[
                        ColumnInfo("order_id", "number", True),
                        ColumnInfo("user_id", "number", False),
                        ColumnInfo("total", "number", False)
                    ]
                )
            ],
            foreign_keys=[("orders", "user_id", "users", "id")]
        )
    
    def test_compact_format(self):
        """Test compact serialization format."""
        serializer = SchemaSerializer(format="compact")
        result = serializer.serialize(self.schema)
        assert "users" in result
        assert "orders" in result
        assert "id" in result
        assert "name" in result
    
    def test_create_table_format(self):
        """Test CREATE TABLE format."""
        serializer = SchemaSerializer(format="create_table")
        result = serializer.serialize(self.schema)
        assert "CREATE TABLE" in result
        assert "PRIMARY KEY" in result
        assert "FOREIGN KEY" in result
        assert "users" in result
        assert "orders" in result
    
    def test_detailed_format(self):
        """Test detailed format."""
        serializer = SchemaSerializer(format="detailed")
        result = serializer.serialize(self.schema)
        assert "Table:" in result or "users" in result
        assert "orders" in result
    
    def test_invalid_format(self):
        """Test invalid format raises error."""
        serializer = SchemaSerializer(format="invalid")
        with pytest.raises(ValueError):
            serializer.serialize(self.schema)


class TestValidation:
    """Test validation functions."""
    
    def test_validate_valid_sample(self):
        """Test validation of valid sample."""
        import tempfile
        
        cols = [ColumnInfo("id", "number", True)]
        table = TableInfo("users", cols)
        schema = SchemaInfo("test_db", [table], [])
        
        # Create a temporary database file
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        
        sample = Sample(
            dataset="spider",
            sample_id="test_001",
            db_id="test_db",
            question="How many users?",
            gold_sql="SELECT COUNT(*) FROM users",
            schema=schema,
            db_path=db_path
        )
        
        # Should return (True, None)
        is_valid, error = validate_sample(sample)
        assert is_valid is True
        assert error is None
        
        # Clean up
        import os
        os.unlink(db_path)
    
    def test_validate_empty_question(self):
        """Test validation catches empty question."""
        import tempfile
        
        cols = [ColumnInfo("id", "number", True)]
        table = TableInfo("users", cols)
        schema = SchemaInfo("test_db", [table], [])
        
        # Create a temporary database file
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        
        sample = Sample(
            dataset="spider",
            sample_id="test_001",
            db_id="test_db",
            question="",  # Empty question
            gold_sql="SELECT COUNT(*) FROM users",
            schema=schema,
            db_path=db_path
        )
        
        is_valid, error = validate_sample(sample)
        assert is_valid is False
        assert "Question" in error
        
        # Clean up
        import os
        os.unlink(db_path)
    
    def test_validate_empty_sql(self):
        """Test validation catches empty SQL."""
        import tempfile
        
        cols = [ColumnInfo("id", "number", True)]
        table = TableInfo("users", cols)
        schema = SchemaInfo("test_db", [table], [])
        
        # Create a temporary database file
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        
        sample = Sample(
            dataset="spider",
            sample_id="test_001",
            db_id="test_db",
            question="How many users?",
            gold_sql="",  # Empty SQL
            schema=schema,
            db_path=db_path
        )
        
        is_valid, error = validate_sample(sample)
        assert is_valid is False
        assert "SQL" in error
        
        # Clean up
        import os
        os.unlink(db_path)
    
    def test_validate_no_tables(self):
        """Test validation catches schema with no tables."""
        import tempfile
        
        schema = SchemaInfo("test_db", [], [])  # No tables
        
        # Create a temporary database file
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        
        sample = Sample(
            dataset="spider",
            sample_id="test_001",
            db_id="test_db",
            question="How many users?",
            gold_sql="SELECT COUNT(*) FROM users",
            schema=schema,
            db_path=db_path
        )
        
        is_valid, error = validate_sample(sample)
        assert is_valid is False
        assert "table" in error.lower()
        
        # Clean up
        import os
        os.unlink(db_path)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
