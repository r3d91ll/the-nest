"""
BDH Utilities Package

Shared utilities for experiments, training, and analysis across the BDH project.

Subpackages:
- dashboard: Live monitoring dashboard for experiments (live_monitor.py, gallery.py)
"""

from .experiment_utils import (
    add_clean_start_argument,
    clean_experiment_artifacts,
    check_existing_checkpoints,
    handle_clean_start,
    generate_experiment_readme,
    update_readme_section,
)

# Dashboard components available at src.utils.dashboard
# Usage: python -m src.utils.dashboard.live_monitor --experiment ...
# Usage: python -m src.utils.dashboard.gallery --port 8051

__all__ = [
    'add_clean_start_argument',
    'clean_experiment_artifacts',
    'check_existing_checkpoints',
    'handle_clean_start',
    'generate_experiment_readme',
    'update_readme_section',
]
