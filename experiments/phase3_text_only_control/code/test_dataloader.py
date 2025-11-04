#!/usr/bin/env python3
"""
Quick test of curriculum cycling dataloader with new datasets.
"""

import sys
from pathlib import Path

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent))

from curriculum_cycling_dataloader import CurriculumCyclingDataLoader

# Test initialization
datasets_root = Path(__file__).parent.parent.parent.parent / "training-datasets"

print(f"\n{'='*70}")
print(f"TESTING CURRICULUM CYCLING DATALOADER")
print(f"{'='*70}\n")

print(f"Datasets root: {datasets_root}")
print(f"Exists: {datasets_root.exists()}\n")

# Initialize dataloader
dataloader = CurriculumCyclingDataLoader(
    datasets_root=datasets_root,
    batch_size=4,
    block_size=256,
    device='cpu'
)

print(f"\n{'='*70}")
print(f"DATALOADER INITIALIZED SUCCESSFULLY")
print(f"{'='*70}\n")

# Test getting a few batches from each level
print("Testing batch generation from each curriculum level...\n")

for level_idx in range(len(dataloader.levels)):
    level = dataloader.levels[level_idx]
    print(f"L{level.level} - {level.name}:")
    print(f"  Sources: {len(level.sources)}")
    print(f"  Total samples: {level.total_samples:,}")

    if level.total_samples > 0:
        # Get one batch
        try:
            x, y = dataloader.get_batch()
            print(f"  ✅ Batch shape: x={x.shape}, y={y.shape}")
        except Exception as e:
            print(f"  ❌ Error getting batch: {e}")
    else:
        print(f"  ⚠️  No samples (level will be skipped)")

    # Move to next level
    dataloader.advance_level()
    print()

print(f"{'='*70}")
print(f"TEST COMPLETE - All levels tested")
print(f"{'='*70}\n")
