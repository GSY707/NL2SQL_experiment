"""
Progress Tracker

Tracks and displays experiment progress.
"""

import time
import logging
import os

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
        self.skipped = 0
        self.start_time = time.time()
        self.silent = os.environ.get("NL2SQL_PROGRESS_SILENT", "0") == "1"
        self.print_interval_sec = float(os.environ.get("NL2SQL_PROGRESS_INTERVAL_SEC", "2"))
        self._last_print_ts = 0.0
    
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
        elif status == "skipped":
            self.skipped += 1
        
        # Calculate stats
        elapsed = time.time() - self.start_time
        rate = self.completed / elapsed if elapsed > 0 else 0
        remaining_count = self.total - self.completed - self.failed - self.skipped
        remaining = remaining_count / rate if rate > 0 else 0

        if self.silent:
            return

        now = time.time()
        processed = self.completed + self.failed + self.skipped
        is_last = processed >= self.total
        if (not is_last) and (now - self._last_print_ts < self.print_interval_sec):
            return

        self._last_print_ts = now
        
        # Print progress
        print(
            f"  [{self.completed + self.failed + self.skipped}/{self.total}] "
            f"Success: {self.completed}, Failed: {self.failed}, Skipped: {self.skipped} "
            f"| {rate:.2f} samples/s "
            f"| ETA: {remaining/60:.1f} min",
            end="\n" if is_last else "\r"
        )
    
    def get_summary(self) -> dict:
        """Get progress summary."""
        elapsed = time.time() - self.start_time
        return {
            "total": self.total,
            "completed": self.completed,
            "failed": self.failed,
            "skipped": self.skipped,
            "remaining": self.total - self.completed - self.failed - self.skipped,
            "elapsed_time_ms": int(elapsed * 1000),
            "avg_time_per_sample_ms": int(elapsed / self.completed * 1000) if self.completed > 0 else 0
        }
