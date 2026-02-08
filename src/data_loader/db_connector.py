"""
Database Connector

Provides connection and query execution for SQLite databases.
"""

import sqlite3
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


class DBConnector:
    """Connects to and queries SQLite databases."""
    
    def __init__(self, db_path: str):
        """
        Initialize connector.
        
        Args:
            db_path: Path to SQLite database file
        """
        self.db_path = db_path
        self.connection: Optional[sqlite3.Connection] = None
    
    def connect(self):
        """Establish database connection."""
        if self.connection is None:
            self.connection = sqlite3.connect(self.db_path)
            self.connection.row_factory = sqlite3.Row
    
    def close(self):
        """Close database connection."""
        if self.connection:
            self.connection.close()
            self.connection = None
    
    def execute(self, sql: str, timeout: int = 30) -> tuple[list[tuple], list[str]]:
        """
        Execute SQL query.
        
        Args:
            sql: SQL query string
            timeout: Query timeout in seconds
            
        Returns:
            Tuple of (results, column_names)
        """
        if self.connection is None:
            self.connect()
        
        try:
            cursor = self.connection.cursor()
            cursor.execute(f"PRAGMA busy_timeout = {timeout * 1000}")
            cursor.execute(sql)
            
            results = cursor.fetchall()
            column_names = [desc[0] for desc in cursor.description] if cursor.description else []
            
            return results, column_names
            
        except sqlite3.Error as e:
            logger.error(f"SQL execution error: {e}")
            raise
        except Exception as e:
            logger.error(f"Unexpected error: {e}")
            raise
    
    def __enter__(self):
        """Context manager entry."""
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit."""
        self.close()
