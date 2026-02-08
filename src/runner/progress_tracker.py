"""
Progress Tracker

Tracks and displays experiment progress.
"""

import time
import logging

logger = logging.getLogger(__name__)


class ProgressTracker:
    """Tracks experiment progress."""
    
    def __init__(self, total: int, experiment_id: str):
        """
        Initialize tracker.
        
        Args:
            total: Total number of samples
            experiment_id: Experiment identifier
        """
        self.total = total
        self.experiment_id = experiment_id
        self.completed = 0
        self.failed = 0
        self.start_time = time.time()
    
    def update(self, sample_id: str, status: str):
        """
        Update progress.
        
        Args:
            sample_id: Sample ID
            status: Status ("success", "error", "timeout", etc.)
        """
        if status == "success":
            self.completed += 1
        elif status in ["error", "timeout", "max_retries"]:
            self.failed += 1
        
        # Calculate stats
        elapsed = time.time() - self.start_time
        rate = self.completed / elapsed if elapsed > 0 else 0
        remaining = (self.total - self.completed - self.failed) / rate if rate > 0 else 0
        
        # Print progress
        print(
            f"  [{self.completed + self.failed}/{self.total}] "
            f"Success: {self.completed}, Failed: {self.failed} "
            f"| {rate:.2f} samples/s "
            f"| ETA: {remaining/60:.1f} min",
            end="\r"
        )
    
    def get_summary(self) -> dict:
        """Get progress summary."""
        elapsed = time.time() - self.start_time
        return {
            "total": self.total,
            "completed": self.completed,
            "failed": self.failed,
            "remaining": self.total - self.completed - self.failed,
            "elapsed_time_ms": int(elapsed * 1000),
            "avg_time_per_sample_ms": int(elapsed / self.completed * 1000) if self.completed > 0 else 0
        }
