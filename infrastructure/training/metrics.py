"""
BDH Metrics Logging

Reusable metrics logging infrastructure for training runs.
"""

import json
import time
from pathlib import Path
from typing import Any, Dict, Optional


class MetricsLogger:
    """
    Logs training metrics to JSONL file for dashboard consumption.

    Features:
    - Append-only JSONL format
    - Automatic timestamp
    - Flexible additional metrics via kwargs
    """

    def __init__(self, output_dir: Path, filename: str = "metrics.jsonl"):
        """
        Args:
            output_dir: Directory to write metrics file
            filename: Name of metrics file (default: metrics.jsonl)
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_file = self.output_dir / filename
        self.start_time = time.time()

    def log(self,
            iteration: int,
            loss: float,
            lr: float,
            **kwargs: Any) -> None:
        """
        Log training metrics.

        Args:
            iteration: Current training iteration
            loss: Training loss value
            lr: Current learning rate
            **kwargs: Additional metrics (e.g., convergence_pct, layer_activations, gpu_util)
        """
        elapsed_time = time.time() - self.start_time

        metrics = {
            'iteration': iteration,
            'timestamp': time.time(),
            'loss': float(loss),
            'lr': lr,
            'elapsed_time': elapsed_time,
            **kwargs
        }

        with open(self.metrics_file, 'a') as f:
            json.dump(metrics, f)
            f.write('\n')

    def log_dict(self, metrics_dict: Dict[str, Any]) -> None:
        """
        Log a complete metrics dictionary.

        Args:
            metrics_dict: Dictionary of metrics to log
        """
        # Ensure timestamp is present
        if 'timestamp' not in metrics_dict:
            metrics_dict['timestamp'] = time.time()

        # Add elapsed time if not present
        if 'elapsed_time' not in metrics_dict:
            metrics_dict['elapsed_time'] = time.time() - self.start_time

        with open(self.metrics_file, 'a') as f:
            json.dump(metrics_dict, f)
            f.write('\n')

    def get_last_n_metrics(self, n: int = 100) -> list[Dict[str, Any]]:
        """
        Read the last N metrics entries.

        Args:
            n: Number of recent entries to return

        Returns:
            List of metrics dictionaries
        """
        if not self.metrics_file.exists():
            return []

        metrics = []
        with open(self.metrics_file, 'r') as f:
            for line in f:
                try:
                    metrics.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

        return metrics[-n:] if len(metrics) > n else metrics

    def get_all_metrics(self) -> list[Dict[str, Any]]:
        """
        Read all metrics entries.

        Returns:
            List of all metrics dictionaries
        """
        if not self.metrics_file.exists():
            return []

        metrics = []
        with open(self.metrics_file, 'r') as f:
            for line in f:
                try:
                    metrics.append(json.loads(line))
                except json.JSONDecodeError:
                    continue

        return metrics

    def reset(self) -> None:
        """Clear metrics file and reset start time."""
        if self.metrics_file.exists():
            self.metrics_file.unlink()
        self.start_time = time.time()
