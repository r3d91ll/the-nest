"""
BDH Dashboard Components

Reusable components for experiment visualization and monitoring.

IMPORTANT: BDH uses iterative application of shared parameters, NOT separate layers.
Terminology: "Iteration N" not "Layer N"
"""

from .experiment_card import create_experiment_card, find_experiment_runs
from .live_metrics import LiveMetricsMonitor
from .iteration_viz import create_iteration_visualization

__all__ = [
    'create_experiment_card',
    'find_experiment_runs',
    'LiveMetricsMonitor',
    'create_iteration_visualization'
]
