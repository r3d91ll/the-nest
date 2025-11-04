#!/usr/bin/env python3
"""
Curriculum Cycling DataLoader for Phase 3 - Text-Only Control

Key Innovation: CURRICULUM CYCLING (not random sampling!)

Training pattern:
  Cycle 1: L0 → L1 → L2 → L3 → L4 → L5
  Cycle 2: L0 → L1 → L2 → L3 → L4 → L5
  ...repeat...

This creates compositional pressure: model sees primitives first,
then compositions, forcing hierarchical learning.

Curriculum Levels (Education Metaphor):
  L0: Preschool - Characters (a, b, c, +, -)
  L1: Kindergarten - Syllables & morphemes (ba, ca, mis, pre, ing)
  L2: Grade School - Words & simple ops (cat, dog, 3+4=7)
  L3: Middle School - Sentences & multi-step reasoning
  L4: High School - Paragraphs & functions
  L5: College - Algorithms & abstract reasoning

Created: 2025-11-03
"""

import json
import random
import torch
import linecache
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class CurriculumLevel:
    """Single curriculum level with associated data sources."""
    level: int  # 0-5
    name: str   # 'Preschool', 'Kindergarten', etc.
    sources: List[Path]  # JSONL files for this level
    total_samples: int = 0

    def __post_init__(self):
        """Count total samples across all sources."""
        self.total_samples = 0
        for path in self.sources:
            if path.exists():
                with open(path) as f:
                    self.total_samples += sum(1 for _ in f)


class CurriculumCyclingDataLoader:
    """
    Curriculum cycling dataloader for Phase 3.

    Unlike Phase 1/2's random sampling, this loader presents data
    sequentially: L0 → L1 → L2 → L3 → L4 → L5, then repeats.

    This creates strong compositional pressure:
    - Every cycle starts with primitives (characters)
    - Then syllables (compositional units)
    - Then words (compositions of syllables)
    - Then increasingly complex cognitive tasks

    The model CANNOT skip steps - it must learn hierarchically.
    """

    def __init__(
        self,
        datasets_root: Path,
        batch_size: int = 1,
        block_size: int = 256,
        device: str = 'cuda',
        split: str = 'train',
        vocab_size: int = 256,
        curriculum_levels: Optional[List[CurriculumLevel]] = None
    ):
        """
        Initialize curriculum cycling dataloader.

        Args:
            datasets_root: Root directory containing all datasets
            batch_size: Batch size for training
            block_size: Context window size
            device: Device to load tensors on
            split: 'train' or 'val' (currently only train supported)
            vocab_size: Vocabulary size (256 for byte-level)
            curriculum_levels: Optional custom curriculum structure
        """
        self.datasets_root = Path(datasets_root)
        self.batch_size = batch_size
        self.block_size = block_size
        self.device = device
        self.split = split
        self.vocab_size = vocab_size

        # Curriculum state
        self.current_level_idx = 0  # Start at L0
        self.cycle_count = 0

        # Track batches for periodic cache clearing
        self.batch_count = 0
        self.cache_clear_interval = 100

        # Load curriculum structure
        print(f"\n{'='*70}")
        print(f"Curriculum Cycling DataLoader - Phase 3 Text-Only Control")
        print(f"{'='*70}")

        if curriculum_levels is None:
            self.levels = self._create_default_curriculum()
        else:
            self.levels = curriculum_levels

        # Print curriculum info
        total_samples = sum(level.total_samples for level in self.levels)
        print(f"\n✓ Curriculum: {len(self.levels)} levels")
        print(f"✓ Total samples: {total_samples:,}")
        print(f"✓ Training strategy: Sequential cycling (L0→L{len(self.levels)-1}, repeat)")
        print(f"\nCurriculum Structure:")
        for level in self.levels:
            print(f"  L{level.level} - {level.name:15s}: {level.total_samples:,} samples from {len(level.sources)} source(s)")
        print(f"{'='*70}\n")

    def __del__(self):
        """Clean up linecache on destruction."""
        linecache.clearcache()

    def _create_default_curriculum(self) -> List[CurriculumLevel]:
        """
        Create default 6-level curriculum with progressive pedagogy.

        Progressive Narrative Curriculum (Phase 3 Enhanced):
          L0: Preschool - Characters (simple numbers, operators)
          L1: Elementary - Syllables & simple words
          L2: Grade School - Simple functions (existing)
          L3: Middle School - Math primitives (variables, functions, boolean logic)
          L4: High School - OS operations & coding basics
          L5: College - Algorithms (existing)

        Each level prepares skills for the next:
          L3 math primitives → L4 coding concepts → L5 algorithms

        Returns:
            List of CurriculumLevel objects
        """
        levels = []

        # L0: Preschool - Characters (unchanged)
        l0_sources = [self.datasets_root / 'arithmetic' / 'level0.jsonl']
        levels.append(CurriculumLevel(
            level=0,
            name="Preschool",
            sources=[p for p in l0_sources if p.exists()]
        ))

        # L1: Elementary - Syllables (✅ NEW: generated dataset)
        syllable_path = self.datasets_root / 'syllables.jsonl'
        if syllable_path.exists():
            l1_sources = [syllable_path]
        else:
            # Fallback to arithmetic level1 if not generated yet
            l1_sources = [self.datasets_root / 'arithmetic' / 'level1.jsonl']
        levels.append(CurriculumLevel(
            level=1,
            name="Elementary",
            sources=[p for p in l1_sources if p.exists()]
        ))

        # L2: Grade School - Simple functions (unchanged)
        l2_sources = [self.datasets_root / 'python_examples' / 'level2.jsonl']
        levels.append(CurriculumLevel(
            level=2,
            name="Grade School",
            sources=[p for p in l2_sources if p.exists()]
        ))

        # L3: Middle School - Math primitives (✅ NEW: prepares for L4)
        # Variables, functions, boolean logic, conditionals
        math_prims_path = self.datasets_root / 'math_primitives.jsonl'
        if math_prims_path.exists():
            l3_sources = [math_prims_path]
        else:
            # Fallback to python examples level3
            l3_sources = [self.datasets_root / 'python_examples' / 'level3.jsonl']
        levels.append(CurriculumLevel(
            level=3,
            name="Middle School",
            sources=[p for p in l3_sources if p.exists()]
        ))

        # L4: High School - OS operations & coding (✅ NEW: uses L3 skills)
        # File operations, OS commands, control flow, data structures
        os_ops_path = self.datasets_root / 'os_operations.jsonl'
        if os_ops_path.exists():
            l4_sources = [os_ops_path]
        else:
            # Fallback to python examples level4
            l4_sources = [self.datasets_root / 'python_examples' / 'level4.jsonl']
        levels.append(CurriculumLevel(
            level=4,
            name="High School",
            sources=[p for p in l4_sources if p.exists()]
        ))

        # L5: College - Algorithms (unchanged)
        l5_sources = [self.datasets_root / 'python_examples' / 'level5.jsonl']
        levels.append(CurriculumLevel(
            level=5,
            name="College",
            sources=[p for p in l5_sources if p.exists()]
        ))

        # Verify at least some levels exist
        valid_levels = [l for l in levels if l.total_samples > 0]
        if not valid_levels:
            raise ValueError(f"No valid curriculum levels found in {self.datasets_root}")

        return valid_levels

    def _read_line_from_file(self, file_path: Path, line_idx: int) -> str:
        """
        Read a specific line from a file (lazy loading with caching).

        Args:
            file_path: Path to JSONL file
            line_idx: Zero-indexed line number

        Returns:
            Text string from that line
        """
        # linecache uses 1-indexed lines
        line = linecache.getline(str(file_path), line_idx + 1)

        if not line:
            return ""

        try:
            data = json.loads(line)
            return data.get('text', '')
        except json.JSONDecodeError:
            return ""

    def get_batch(self) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Sample a batch from the current curriculum level.

        Returns:
            Tuple of (x, y, metadata):
                x: Input tensor [batch_size, block_size]
                y: Target tensor [batch_size, block_size]
                metadata: Dictionary with curriculum info
        """
        # Get current level
        level = self.levels[self.current_level_idx]

        # Advance to next level for next batch
        self.current_level_idx = (self.current_level_idx + 1) % len(self.levels)

        # Track cycle completions
        if self.current_level_idx == 0:
            self.cycle_count += 1

        # Sample from current level
        max_attempts = 100
        for _ in range(max_attempts):
            # Pick random source from this level
            source_path = random.choice(level.sources)

            # Count lines in this file (cached)
            with open(source_path) as f:
                line_count = sum(1 for _ in f)

            if line_count == 0:
                continue

            # Sample random line
            line_idx = random.randint(0, line_count - 1)
            text = self._read_line_from_file(source_path, line_idx)

            # Encode to bytes (vocab_size=256)
            data = torch.tensor([ord(c) % self.vocab_size for c in text], dtype=torch.long)

            # Skip if text is too short
            if len(data) < self.block_size + 1:
                continue

            # Create input/target pairs
            ix = torch.randint(len(data) - self.block_size, (self.batch_size,))
            x = torch.stack([data[i:i+self.block_size] for i in ix])
            y = torch.stack([data[i+1:i+self.block_size+1] for i in ix])

            # Move to device
            x, y = x.to(self.device), y.to(self.device)

            # Periodic cache clearing
            self.batch_count += 1
            if self.batch_count % self.cache_clear_interval == 0:
                linecache.clearcache()

            # Return with curriculum metadata
            metadata = {
                'curriculum_level': level.level,
                'level_name': level.name,
                'cycle_count': self.cycle_count,
                'modality': 'text'  # Always text for Phase 3
            }

            return x, y, metadata

        # If we couldn't find long enough sample, pad the last one
        data = torch.tensor([ord(c) % self.vocab_size for c in text], dtype=torch.long)

        if len(data) < self.block_size + 1:
            padding = torch.zeros(self.block_size + 1 - len(data), dtype=torch.long)
            data = torch.cat([data, padding])

        x = data[:self.block_size].unsqueeze(0)
        y = data[1:self.block_size+1].unsqueeze(0)

        x, y = x.to(self.device), y.to(self.device)

        metadata = {
            'curriculum_level': level.level,
            'level_name': level.name,
            'cycle_count': self.cycle_count,
            'modality': 'text'
        }

        return x, y, metadata

    def get_curriculum_info(self) -> Dict:
        """
        Get information about curriculum structure.

        Returns:
            Dictionary with curriculum metadata
        """
        level_info = []
        for level in self.levels:
            level_info.append({
                'level': level.level,
                'name': level.name,
                'samples': level.total_samples,
                'sources': len(level.sources)
            })

        return {
            'num_levels': len(self.levels),
            'total_samples': sum(l.total_samples for l in self.levels),
            'current_level': self.current_level_idx,
            'cycle_count': self.cycle_count,
            'levels': level_info,
            'split': self.split,
            'strategy': 'curriculum_cycling'
        }


def test_curriculum_cycling():
    """Test the CurriculumCyclingDataLoader."""
    print("\n" + "="*70)
    print("Testing CurriculumCyclingDataLoader")
    print("="*70)

    datasets_root = Path("/home/todd/olympus/models/BDH/training-datasets")

    loader = CurriculumCyclingDataLoader(
        datasets_root=datasets_root,
        batch_size=1,
        block_size=256,
        device='cpu',
        split='train'
    )

    # Test batch sampling (should follow L0 → L1 → L2 → L3 → L4 → L5 pattern)
    print("\nTesting curriculum cycling pattern:")
    print("Expected: L0 → L1 → L2 → L3 → L4 → L5 → L0 → L1 → ...")

    level_sequence = []
    for i in range(15):  # 2.5 cycles
        x, y, metadata = loader.get_batch()
        level = metadata['curriculum_level']
        name = metadata['level_name']
        cycle = metadata['cycle_count']
        level_sequence.append(level)
        print(f"  Batch {i+1:2d}: L{level} - {name:15s} (Cycle {cycle}) | Shape {x.shape}")

    # Verify cycling pattern
    print("\nVerifying curriculum cycling:")
    expected_pattern = [0, 1, 2, 3, 4, 5] * 3  # 3 full cycles
    actual_pattern = level_sequence[:len(expected_pattern)]

    if actual_pattern == expected_pattern[:len(actual_pattern)]:
        print("  ✓ Curriculum cycling pattern CORRECT!")
        print(f"  Pattern: {actual_pattern}")
    else:
        print("  ✗ Curriculum cycling pattern INCORRECT!")
        print(f"  Expected: {expected_pattern[:len(actual_pattern)]}")
        print(f"  Actual:   {actual_pattern}")

    # Show curriculum info
    print("\nCurriculum info:")
    info = loader.get_curriculum_info()
    print(f"  Levels: {info['num_levels']}")
    print(f"  Total samples: {info['total_samples']:,}")
    print(f"  Current level: {info['current_level']}")
    print(f"  Completed cycles: {info['cycle_count']}")
    print(f"  Strategy: {info['strategy']}")

    print("\n" + "="*70)
    print("✓ CurriculumCyclingDataLoader Test Complete!")
    print("="*70 + "\n")


if __name__ == "__main__":
    test_curriculum_cycling()
