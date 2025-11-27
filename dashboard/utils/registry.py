"""
Shared registry utilities for dashboard pages.

Provides centralized access to:
- Training datasets registry
- Runs registry (configured training runs)
"""

import json
from pathlib import Path

# Base paths
PROJECT_ROOT = Path(__file__).parent.parent.parent  # utils -> dashboard -> project root
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
TRAINING_DATASETS_DIR = PROJECT_ROOT / "training-datasets"

# Registry file paths
RUNS_REGISTRY_PATH = EXPERIMENTS_DIR / "runs_registry.json"
TRAINING_REGISTRY_PATH = TRAINING_DATASETS_DIR / "training_registry.json"


# =============================================================================
# Runs Registry (configured training runs)
# =============================================================================

def load_runs_registry():
    """Load runs registry (configured training runs)."""
    if RUNS_REGISTRY_PATH.exists():
        try:
            with open(RUNS_REGISTRY_PATH) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            pass
    return []


def save_runs_registry(runs):
    """Save runs registry."""
    RUNS_REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RUNS_REGISTRY_PATH, 'w') as f:
        json.dump(runs, f, indent=2)


def load_configured_run(run_id):
    """Load a configured run from the registry by ID."""
    runs = load_runs_registry()
    for run in runs:
        if run.get('id') == run_id:
            return run
    return None


def delete_configured_run(run_id):
    """Delete a configured run from the registry."""
    runs = load_runs_registry()
    original_count = len(runs)
    runs = [r for r in runs if r.get('id') != run_id]
    if len(runs) < original_count:
        save_runs_registry(runs)
        return True
    return False


# =============================================================================
# Training Datasets Registry
# =============================================================================

def load_training_datasets():
    """Load training datasets from registry."""
    if TRAINING_REGISTRY_PATH.exists():
        try:
            with open(TRAINING_REGISTRY_PATH) as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            pass
    return []


def save_training_datasets(datasets):
    """Save training datasets registry."""
    TRAINING_REGISTRY_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(TRAINING_REGISTRY_PATH, 'w') as f:
        json.dump(datasets, f, indent=2)
