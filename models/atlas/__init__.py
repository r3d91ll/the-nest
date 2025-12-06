"""
Atlas: Learning to Optimally Memorize at Test Time

This module provides access to the Atlas architecture from Todd_Atlas.
Atlas implements neural memory with test-time optimization for long-context understanding.

Key Concepts (from Weaver Space Theory):
- Storage Data Space: Static model weights on disk
- Compute Data Space: Loaded parameters in VRAM
- Weaver Space: Dynamic geometric construction during inference (where conveyance happens)

Atlas uniquely enables Weaver Space measurement because:
1. Persistent Memory State (M_t) - crystallized snapshot of geometric construction
2. Newton-Schulz Iterations - observable test-time compute budget
3. Omega Rule Windows - bounded, measurable construction contexts
4. Surprise Metric (S_t) - direct semantic investment proxy

Source: /home/todd/olympus/git-repos/Todd_Atlas
Paper: arXiv:2505.23735
"""

import sys
from pathlib import Path

# Add Todd_Atlas to path for imports
TODD_ATLAS_PATH = Path("/home/todd/olympus/git-repos/Todd_Atlas")
if str(TODD_ATLAS_PATH) not in sys.path:
    sys.path.insert(0, str(TODD_ATLAS_PATH))

# Re-export main classes
from titans_atlas.models import Atlas, OmegaNet, DeepTransformer
from titans_atlas.configs import (
    AtlasConfig,
    MemoryConfig,
    AttentionConfig,
    TrainingConfig,
    atlas_small,
    atlas_medium,
    atlas_large,
    atlas_36m,
    atlas_500m,
)
from titans_atlas.metrics import (
    WeaverSpaceMetrics,
    MemoryTrajectoryCapture,
    AttentionGeometryTracker,
    ManifoldEvolutionMonitor,
    OmegaQualityMeasure,
)

__all__ = [
    # Models
    "Atlas",
    "OmegaNet",
    "DeepTransformer",
    # Configs
    "AtlasConfig",
    "MemoryConfig",
    "AttentionConfig",
    "TrainingConfig",
    # Presets
    "atlas_small",
    "atlas_medium",
    "atlas_large",
    "atlas_36m",
    "atlas_500m",
    # Weaver Space Metrics
    "WeaverSpaceMetrics",
    "MemoryTrajectoryCapture",
    "AttentionGeometryTracker",
    "ManifoldEvolutionMonitor",
    "OmegaQualityMeasure",
]

# Version info
__version__ = "0.1.0"
__source__ = str(TODD_ATLAS_PATH)
