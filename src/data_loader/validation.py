"""
Data Validation Utilities

Provides validation functions for loaded data.
"""

import os
import logging
from typing import Optional

from .models import Sample

logger = logging.getLogger(__name__)


def validate_sample(sample: Sample) -> tuple[bool, Optional[str]]:
    """
    Validate a single sample.
    
    Args:
        sample: Sample to validate
        
    Returns:
        Tuple of (is_valid, error_message)
    """
    # 1. Database file exists
    if not os.path.exists(sample.db_path):
        return False, f"Database file not found: {sample.db_path}"
    
    # 2. Gold SQL is not empty
    if not sample.gold_sql or sample.gold_sql.strip() == "":
        return False, "Gold SQL is empty"
    
    # 3. Question is not empty
    if not sample.question or sample.question.strip() == "":
        return False, "Question is empty"
    
    # 4. Schema has tables
    if not sample.schema.tables:
        return False, "Schema has no tables"
    
    # 5. Foreign key references are valid
    table_names = {t.table_name for t in sample.schema.tables}
    for (t1, c1, t2, c2) in sample.schema.foreign_keys:
        if t1 not in table_names or t2 not in table_names:
            logger.warning(
                f"Invalid foreign key in {sample.sample_id}: "
                f"{t1}.{c1} -> {t2}.{c2}"
            )
    
    return True, None
