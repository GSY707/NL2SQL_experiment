"""
SQL Extractor

Extracts SQL queries from LLM responses using various patterns.
"""

import re
import logging
from typing import Optional

logger = logging.getLogger(__name__)


class SQLExtractor:
    """Extracts SQL queries from LLM responses."""
    
    # Regex patterns for SQL extraction (ordered by priority)
    PATTERNS = [
        # Pattern 1: Markdown SQL/SQLite code block
        re.compile(r"```(?:sql|sqlite)\s+(.*?)\s*```", re.DOTALL | re.IGNORECASE),
        
        # Pattern 2: Generic code block containing SQL
        re.compile(r"```\s*((?:SELECT|WITH|INSERT|UPDATE|DELETE).*?)\s*```", re.DOTALL | re.IGNORECASE),
        
        # Pattern 3: SQL with prefix (e.g., "SQL:", "Query:")
        re.compile(r"(?:SQL|Query|Answer):\s*(SELECT.*?)(?:\n\n|\Z)", re.DOTALL | re.IGNORECASE),
        
        # Pattern 4: Plain SQL (starting with SELECT, WITH, INSERT, UPDATE, DELETE)
        re.compile(r"((?:SELECT|WITH|INSERT|UPDATE|DELETE).*?)(?:\n\n|\Z)", re.DOTALL | re.IGNORECASE),
    ]
    
    def extract(self, text: str) -> Optional[str]:
        """
        Extract SQL from text.
        
        Args:
            text: Text containing SQL
            
        Returns:
            Extracted SQL or None if not found
        """
        if not text or not text.strip():
            return None
        
        # Try each pattern
        for pattern in self.PATTERNS:
            match = pattern.search(text)
            if match:
                # Get the matched group (first capture group if available)
                try:
                    sql = match.group(1).strip()
                except IndexError:
                    sql = match.group(0).strip()
                # Clean up common artifacts
                sql = self._clean_sql(sql)
                logger.debug(f"Extracted SQL using pattern: {pattern.pattern[:50]}...")
                return sql
        
        # If no pattern matched, check if the entire response looks like SQL
        if self._looks_like_sql(text):
            logger.debug("Using entire text as SQL")
            return self._clean_sql(text.strip())
        
        logger.warning("Failed to extract SQL from response")
        return None
    
    def _clean_sql(self, sql: str) -> str:
        """Clean up extracted SQL."""
        # Remove leading/trailing whitespace
        sql = sql.strip()
        
        # Remove trailing semicolon if present
        if sql.endswith(";"):
            sql = sql[:-1].strip()
        
        # Remove common prefixes
        prefixes = ["sql:", "query:", "answer:", "result:"]
        for prefix in prefixes:
            if sql.lower().startswith(prefix):
                sql = sql[len(prefix):].strip()
        
        return sql
    
    def _looks_like_sql(self, text: str) -> bool:
        """Check if text looks like a SQL query."""
        text_upper = text.upper().strip()
        sql_keywords = ["SELECT", "INSERT", "UPDATE", "DELETE", "WITH", "CREATE", "DROP"]
        
        # Check if starts with SQL keyword
        for keyword in sql_keywords:
            if text_upper.startswith(keyword):
                return True
        
        return False
