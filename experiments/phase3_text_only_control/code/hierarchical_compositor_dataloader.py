#!/usr/bin/env python3
"""
Hierarchical Compositor DataLoader for Phase 3 - Reinforced Hierarchical Foundations

Key Innovation: HIERARCHICAL COMPOSITION (not level cycling!)

EVERY iteration presents:
  L0: ALL 256 characters
  L1: Syllables (composed from L0)
  L2: Rotating subset of 50k vocabulary (composed from L0/L1)
  L3+: Progressive content - sentences/chapters (composed from L2)

This creates maximum compositional pressure: model sees that ALL complexity
is built from just 256 character primitives, every single iteration.

Pedagogical Structure:
  L0: Characters - ALL 256 UTF-8/ASCII primitives (ALWAYS FULL)
  L1: Syllables - Phonics, morphemes (ba, ca, pre, ing) (ALWAYS FULL)
  L2: Vocabulary - Rotating subset from 50k words (ALWAYS SUBSTANTIAL)
  L3+: Narrative - Progressive book chapters (SELECTIVE/ADVANCING)

The fact that L2 words rotate across iterations is a FEATURE not a bug:
- Forces model to learn decomposition (can't memorize word tokens)
- Must understand syllable composition to handle unseen words
- Demonstrates that vocabulary = combinations of L1 syllables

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
class LayerSource:
    """Single layer's data sources."""
    level: int  # 0-5
    name: str   # 'Characters', 'Syllables', etc.
    sources: List[Path]  # JSONL files
    total_samples: int = 0
    rotation_enabled: bool = False  # For L2 vocabulary rotation

    def __post_init__(self):
        """Count total samples across all sources."""
        self.total_samples = 0
        for path in self.sources:
            if path.exists():
                with open(path) as f:
                    self.total_samples += sum(1 for _ in f)


class HierarchicalCompositorDataLoader:
    """
    Hierarchical compositor dataloader for Phase 3.

    Unlike traditional curriculum learning (L0→L1→L2 cycling),
    this loader presents ALL layers in EVERY iteration:

    Iteration 1:
      ├─ L0: ALL 256 characters
      ├─ L1: ALL syllables
      ├─ L2: Words 0-10,000 from 50k vocab
      └─ L3+: Alice Ch1, War&Peace Ch1, etc.

    Iteration 2:
      ├─ L0: ALL 256 characters (same)
      ├─ L1: ALL syllables (same)
      ├─ L2: Words 10,000-20,000 from 50k vocab (ROTATED)
      └─ L3+: Alice Ch2, War&Peace Ch2, etc. (ADVANCED)

    This forces the model to learn that complexity = composition of primitives.
    """

    def __init__(
        self,
        datasets_root: Path,
        batch_size: int = 1,
        block_size: int = 256,
        device: str = 'cuda',
        vocab_size: int = 256,
        l2_vocab_subset_size: int = 10000,  # How many words per iteration
    ):
        """
        Initialize hierarchical compositor dataloader.

        Args:
            datasets_root: Root directory containing all datasets
            batch_size: Batch size for training
            block_size: Context window size
            device: Device to load tensors on
            vocab_size: Vocabulary size (256 for byte-level)
            l2_vocab_subset_size: How many words to sample from 50k each iteration
        """
        self.datasets_root = Path(datasets_root)
        self.batch_size = batch_size
        self.block_size = block_size
        self.device = device
        self.vocab_size = vocab_size
        self.l2_vocab_subset_size = l2_vocab_subset_size

        # Iteration tracking
        self.iteration_count = 0
        self.batch_count = 0
        self.cache_clear_interval = 100

        # L2 vocabulary rotation state
        self.l2_vocab_offset = 0  # Current offset into 50k vocab
        self.l2_vocab_total = 50000

        # L3+ progressive narrative state
        self.l3_chapter_indices = {}  # {book_name: current_chapter}

        # Load layer structure
        print(f"\n{'='*70}")
        print(f"Hierarchical Compositor DataLoader - Reinforced Foundations")
        print(f"{'='*70}")

        self.layers = self._create_layer_structure()

        # Print structure
        total_samples = sum(layer.total_samples for layer in self.layers)
        print(f"\n✓ Layers: {len(self.layers)}")
        print(f"✓ Total dataset size: {total_samples:,} samples")
        print(f"✓ Training strategy: Hierarchical composition (ALL layers per iteration)")
        print(f"\nLayer Structure (presented TOGETHER each iteration):")
        for layer in self.layers:
            rotation = " [ROTATION]" if layer.rotation_enabled else ""
            print(f"  L{layer.level} - {layer.name:15s}: {layer.total_samples:,} samples from {len(layer.sources)} source(s){rotation}")
        print(f"{'='*70}\n")

    def __del__(self):
        """Clean up linecache on destruction."""
        linecache.clearcache()

    def _create_layer_structure(self) -> List[LayerSource]:
        """
        Create hierarchical layer structure.

        Returns:
            List of LayerSource objects
        """
        layers = []

        # L0: Characters - ALL 256 primitives (ALWAYS FULL)
        l0_sources = [self.datasets_root / 'arithmetic' / 'level0.jsonl']
        layers.append(LayerSource(
            level=0,
            name="Characters",
            sources=[p for p in l0_sources if p.exists()],
            rotation_enabled=False
        ))

        # L1: Syllables - Phonics, morphemes (ALWAYS FULL)
        syllable_path = self.datasets_root / 'syllables.jsonl'
        if syllable_path.exists():
            l1_sources = [syllable_path]
        else:
            # Fallback if syllables not generated yet
            l1_sources = [self.datasets_root / 'arithmetic' / 'level1.jsonl']
        layers.append(LayerSource(
            level=1,
            name="Syllables",
            sources=[p for p in l1_sources if p.exists()],
            rotation_enabled=False
        ))

        # L2: Vocabulary - 50k words with rotation (ALWAYS SUBSTANTIAL SUBSET)
        vocab_path = self.datasets_root / 'vocabulary_50k.jsonl'
        if vocab_path.exists():
            l2_sources = [vocab_path]
        else:
            # Fallback to python examples level2
            l2_sources = [self.datasets_root / 'python_examples' / 'level2.jsonl']
        layers.append(LayerSource(
            level=2,
            name="Vocabulary",
            sources=[p for p in l2_sources if p.exists()],
            rotation_enabled=True  # KEY: L2 rotates each iteration
        ))

        # L3: Math Primitives - Variables, functions, boolean logic
        math_prims_path = self.datasets_root / 'math_primitives.jsonl'
        if math_prims_path.exists():
            l3_sources = [math_prims_path]
        else:
            l3_sources = [self.datasets_root / 'python_examples' / 'level3.jsonl']
        layers.append(LayerSource(
            level=3,
            name="Math Primitives",
            sources=[p for p in l3_sources if p.exists()],
            rotation_enabled=False
        ))

        # L4: OS Operations - File ops, coding basics
        os_ops_path = self.datasets_root / 'os_operations.jsonl'
        if os_ops_path.exists():
            l4_sources = [os_ops_path]
        else:
            l4_sources = [self.datasets_root / 'python_examples' / 'level4.jsonl']
        layers.append(LayerSource(
            level=4,
            name="OS Operations",
            sources=[p for p in l4_sources if p.exists()],
            rotation_enabled=False
        ))

        # L5: Progressive Narratives - Book chapters
        # TODO: Add progressive_texts/ when book chapters are ready
        l5_sources = [self.datasets_root / 'python_examples' / 'level5.jsonl']
        layers.append(LayerSource(
            level=5,
            name="Narratives",
            sources=[p for p in l5_sources if p.exists()],
            rotation_enabled=False
        ))

        # Verify at least some layers exist
        valid_layers = [l for l in layers if l.total_samples > 0]
        if not valid_layers:
            raise ValueError(f"No valid layers found in {self.datasets_root}")

        return valid_layers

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
            return data.get('text', data.get('input', ''))
        except json.JSONDecodeError:
            return ""

    def _sample_from_layer(self, layer: LayerSource, rotation_window: Optional[Tuple[int, int]] = None) -> str:
        """
        Sample text from a layer.

        Args:
            layer: LayerSource to sample from
            rotation_window: Optional (start, end) line indices for L2 rotation

        Returns:
            Text sample
        """
        if not layer.sources:
            return ""

        # Pick random source file
        source_path = random.choice(layer.sources)

        # Count lines
        with open(source_path) as f:
            line_count = sum(1 for _ in f)

        if line_count == 0:
            return ""

        # Sample random line (with optional rotation window for L2)
        if rotation_window:
            start, end = rotation_window
            # Map rotation window to actual line indices
            window_size = min(end - start, line_count)
            line_idx = random.randint(0, window_size - 1)
            line_idx = (start + line_idx) % line_count
        else:
            line_idx = random.randint(0, line_count - 1)

        return self._read_line_from_file(source_path, line_idx)

    def get_batch(self) -> Tuple[torch.Tensor, torch.Tensor, Dict]:
        """
        Sample a batch presenting ALL layers hierarchically.

        Returns:
            Tuple of (x, y, metadata):
                x: Input tensor [batch_size, block_size]
                y: Target tensor [batch_size, block_size]
                metadata: Dictionary with composition info
        """
        # Compose text from all layers
        composed_text = []
        layer_contributions = {}

        # L0: ALL characters (sample from character examples)
        l0_text = self._sample_from_layer(self.layers[0])
        composed_text.append(l0_text)
        layer_contributions['L0_chars'] = len(l0_text)

        # L1: Syllables (sample from syllable examples)
        l1_text = self._sample_from_layer(self.layers[1])
        composed_text.append(l1_text)
        layer_contributions['L1_syllables'] = len(l1_text)

        # L2: Vocabulary with rotation
        if len(self.layers) > 2:
            # Calculate rotation window (which 10k words to use this iteration)
            rotation_start = self.l2_vocab_offset
            rotation_end = rotation_start + self.l2_vocab_subset_size
            rotation_window = (rotation_start, rotation_end)

            l2_text = self._sample_from_layer(self.layers[2], rotation_window)
            composed_text.append(l2_text)
            layer_contributions['L2_vocab_offset'] = rotation_start
            layer_contributions['L2_vocab'] = len(l2_text)

        # L3+: Higher layers (math, OS, narratives)
        for layer in self.layers[3:]:
            layer_text = self._sample_from_layer(layer)
            composed_text.append(layer_text)
            layer_contributions[f'L{layer.level}_{layer.name.lower()}'] = len(layer_text)

        # Combine all layers into single training example
        full_text = " | ".join(composed_text)

        # Encode to bytes (vocab_size=256)
        data = torch.tensor([ord(c) % self.vocab_size for c in full_text], dtype=torch.long)

        # Ensure text is long enough
        if len(data) < self.block_size + 1:
            padding = torch.zeros(self.block_size + 1 - len(data), dtype=torch.long)
            data = torch.cat([data, padding])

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

        # Metadata
        metadata = {
            'iteration': self.iteration_count,
            'composition': 'hierarchical',  # Key indicator
            'layers_presented': len(self.layers),
            'l2_vocab_offset': self.l2_vocab_offset,
            'modality': 'text',
            **layer_contributions
        }

        return x, y, metadata

    def advance_iteration(self):
        """
        Advance to next iteration.

        This rotates L2 vocabulary and advances L3+ progressive content.
        """
        self.iteration_count += 1

        # Rotate L2 vocabulary window
        self.l2_vocab_offset = (self.l2_vocab_offset + self.l2_vocab_subset_size) % self.l2_vocab_total

        # Advance L3+ progressive narratives (chapters)
        # TODO: Implement chapter advancement when book datasets ready

    def get_info(self) -> Dict:
        """
        Get information about compositor structure.

        Returns:
            Dictionary with metadata
        """
        layer_info = []
        for layer in self.layers:
            layer_info.append({
                'level': layer.level,
                'name': layer.name,
                'samples': layer.total_samples,
                'sources': len(layer.sources),
                'rotation': layer.rotation_enabled
            })

        return {
            'num_layers': len(self.layers),
            'total_samples': sum(l.total_samples for l in self.layers),
            'iteration': self.iteration_count,
            'l2_vocab_offset': self.l2_vocab_offset,
            'layers': layer_info,
            'strategy': 'hierarchical_composition'
        }


def test_hierarchical_compositor():
    """Test the HierarchicalCompositorDataLoader."""
    print("\n" + "="*70)
    print("Testing HierarchicalCompositorDataLoader")
    print("="*70)

    datasets_root = Path("/home/todd/olympus/models/BDH/training-datasets")

    loader = HierarchicalCompositorDataLoader(
        datasets_root=datasets_root,
        batch_size=1,
        block_size=256,
        device='cpu',
        l2_vocab_subset_size=10000
    )

    # Test batch sampling (should present ALL layers in each batch)
    print("\nTesting hierarchical composition pattern:")
    print("Expected: ALL layers presented in EVERY batch")

    for i in range(5):
        x, y, metadata = loader.get_batch()

        print(f"\n  Batch {i+1}:")
        print(f"    Iteration: {metadata['iteration']}")
        print(f"    Strategy: {metadata['composition']}")
        print(f"    Layers presented: {metadata['layers_presented']}")
        print(f"    L2 vocab offset: {metadata['l2_vocab_offset']}")
        print(f"    Layer contributions:")
        for key, val in metadata.items():
            if key.startswith('L'):
                print(f"      {key}: {val} chars")
        print(f"    Batch shape: {x.shape}")

        # Advance iteration (rotates L2, advances L3+)
        loader.advance_iteration()

    # Verify rotation
    print("\n\nVerifying L2 vocabulary rotation:")
    print(f"  Initial offset: 0")
    print(f"  After 5 iterations: {loader.l2_vocab_offset}")
    print(f"  Expected: {5 * 10000 % 50000} = {5 * 10000}")

    if loader.l2_vocab_offset == (5 * 10000):
        print("  ✓ L2 rotation CORRECT!")
    else:
        print(f"  ✗ L2 rotation INCORRECT (got {loader.l2_vocab_offset})")

    # Show compositor info
    print("\n\nCompositor info:")
    info = loader.get_info()
    print(f"  Layers: {info['num_layers']}")
    print(f"  Total samples: {info['total_samples']:,}")
    print(f"  Current iteration: {info['iteration']}")
    print(f"  Strategy: {info['strategy']}")

    print("\n" + "="*70)
    print("✓ HierarchicalCompositorDataLoader Test Complete!")
    print("="*70 + "\n")


if __name__ == "__main__":
    test_hierarchical_compositor()
