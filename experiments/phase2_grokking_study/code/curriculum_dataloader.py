#!/usr/bin/env python3
"""
Unified Curriculum DataLoader for Phase 2 Grokking Study

Loads all 6 curriculum levels simultaneously from central training-datasets/
and samples according to curriculum weights.

KEY PRINCIPLE: Levels are SAMPLING DISTRIBUTIONS, not training phases.
- All levels loaded at initialization
- Curriculum weights determine sampling probability
- Convergence measured on ENTIRE unified dataset

Created: 2025-11-02
"""

import json
import random
import numpy as np
import torch
import linecache
from pathlib import Path
from typing import List, Dict, Tuple, Optional
from dataclasses import dataclass


@dataclass
class CurriculumWeights:
    """
    Uniform curriculum weights for grokking study.

    CRITICAL: Weights remain constant throughout training to maintain
    a consistent data distribution, which is essential for grokking.

    Shifting weights = moving target = prevents grokking!
    """

    # Uniform weights: Equal sampling from all 6 levels
    UNIFORM = [0.17, 0.17, 0.17, 0.17, 0.16, 0.16]

    @staticmethod
    def get_weights() -> List[float]:
        """
        Get uniform curriculum weights.

        Returns:
            List of 6 weights summing to ~1.0 (uniform distribution)
        """
        return CurriculumWeights.UNIFORM.copy()


class UnifiedCurriculumDataLoader:
    """
    Unified curriculum data loader for all 6 levels.

    Loads datasets from central training-datasets/ directory:
    - Arithmetic (Levels 0-1)
    - ARC Puzzles (Levels 0-5)
    - OS Commands (Levels 1-3)
    - Python Examples (Levels 2-5)
    - Multimodal: COCO, LibriSpeech, ESC-50 (Levels 0-5)

    Samples batches according to curriculum weights that shift over training.
    """

    def __init__(
        self,
        datasets_root: Path,
        batch_size: int = 1,
        block_size: int = 256,
        device: str = 'cuda',
        split: str = 'train',
        vocab_size: int = 256
    ):
        """
        Initialize unified curriculum data loader.

        Args:
            datasets_root: Root directory containing all datasets
            batch_size: Batch size for training
            block_size: Context window size
            device: Device to load tensors on
            split: 'train' or 'val'
            vocab_size: Vocabulary size (256 for byte-level)
        """
        self.datasets_root = Path(datasets_root)
        self.batch_size = batch_size
        self.block_size = block_size
        self.device = device
        self.split = split
        self.vocab_size = vocab_size

        # Uniform curriculum weights (constant throughout training)
        self.curriculum_weights = CurriculumWeights.get_weights()

        # Track batches for periodic cache clearing
        self.batch_count = 0
        self.cache_clear_interval = 100  # Clear linecache every N batches

        # Load all levels simultaneously
        print(f"\n{'='*60}")
        print(f"Loading Unified Curriculum Dataset ({split} split)")
        print(f"{'='*60}")

        self.levels = {}
        for level in range(6):
            print(f"\nLoading Level {level}...")
            self.levels[level] = self._load_level(level)
            print(f"  ✓ Level {level}: {len(self.levels[level])} samples")

        total_samples = sum(len(samples) for samples in self.levels.values())
        print(f"\n✓ Total unified dataset: {total_samples} samples across 6 levels")
        print(f"{'='*60}\n")

    def __del__(self):
        """Clean up linecache on destruction"""
        linecache.clearcache()

    def _load_level(self, level: int) -> List[Dict[str, any]]:
        """
        Load metadata for a specific curriculum level (lazy loading).

        Instead of loading all text into memory, we store file paths and line indices,
        then read on-demand in get_batch().

        Args:
            level: Curriculum level (0-5)

        Returns:
            List of metadata dicts with 'file', 'line_idx', 'source' keys
        """
        samples = []

        # Load arithmetic (Levels 0-1)
        if level in [0, 1]:
            samples.extend(self._load_arithmetic_lazy(level))

        # Load ARC puzzles (Levels 0-5)
        samples.extend(self._load_arc_lazy(level))

        # Load OS commands (Levels 1-3)
        if level in [1, 2, 3]:
            samples.extend(self._load_os_commands_lazy(level))

        # Load Python examples (Levels 2-5)
        if level in [2, 3, 4, 5]:
            samples.extend(self._load_python_examples_lazy(level))

        # Load multimodal data (Levels 0-5)
        # Note: For now, using placeholders - will integrate phase1 data
        # samples.extend(self._load_multimodal_lazy(level))

        return samples

    def _load_arithmetic_lazy(self, level: int) -> List[Dict]:
        """Load arithmetic problems metadata (lazy loading)."""
        arithmetic_dir = self.datasets_root / "arithmetic"
        level_file = arithmetic_dir / f"level{level}.jsonl"

        if not level_file.exists():
            print(f"  ⚠ Arithmetic Level {level} not found: {level_file}")
            return []

        # Count lines without loading into memory
        line_count = 0
        with open(level_file, 'r') as f:
            for _ in f:
                line_count += 1

        # Create metadata entries
        samples = [{'file': level_file, 'line_idx': i, 'source': 'arithmetic'}
                   for i in range(line_count)]

        print(f"  → Arithmetic: {len(samples)} problems")
        return samples

    def _load_arc_lazy(self, level: int) -> List[Dict]:
        """Load ARC puzzles metadata (lazy loading)."""
        arc_dir = self.datasets_root / "arc" / "processed"
        level_file = arc_dir / f"level{level}_{self.split}.jsonl"

        if not level_file.exists():
            print(f"  ⚠ ARC Level {level} not found: {level_file}")
            return []

        # Count lines
        line_count = 0
        with open(level_file, 'r') as f:
            for _ in f:
                line_count += 1

        samples = [{'file': level_file, 'line_idx': i, 'source': 'arc'}
                   for i in range(line_count)]

        print(f"  → ARC Puzzles: {len(samples)} puzzles")
        return samples

    def _load_os_commands_lazy(self, level: int) -> List[Dict]:
        """Load OS commands metadata (lazy loading)."""
        os_dir = self.datasets_root / "os_commands" / "processed"
        level_file = os_dir / f"level{level}_{self.split}.jsonl"

        if not level_file.exists():
            print(f"  ⚠ OS Commands Level {level} not found: {level_file}")
            return []

        # Count lines
        line_count = 0
        with open(level_file, 'r') as f:
            for _ in f:
                line_count += 1

        samples = [{'file': level_file, 'line_idx': i, 'source': 'os_commands'}
                   for i in range(line_count)]

        print(f"  → OS Commands: {len(samples)} commands")
        return samples

    def _load_python_examples_lazy(self, level: int) -> List[Dict]:
        """Load Python math examples metadata (lazy loading)."""
        python_dir = self.datasets_root / "python_examples"
        level_file = python_dir / f"level{level}.jsonl"

        if not level_file.exists():
            print(f"  ⚠ Python Examples Level {level} not found: {level_file}")
            return []

        # Count lines
        line_count = 0
        with open(level_file, 'r') as f:
            for _ in f:
                line_count += 1

        samples = [{'file': level_file, 'line_idx': i, 'source': 'python_examples'}
                   for i in range(line_count)]

        print(f"  → Python Examples: {len(samples)} code snippets")
        return samples

    def _load_multimodal(self, level: int) -> List[str]:
        """
        Load multimodal data (COCO, LibriSpeech, ESC-50) for all levels.

        TODO: Integrate with Phase 1 processed data
        For now, returns empty list as placeholder.
        """
        # Placeholder for multimodal integration
        return []

    def update_curriculum_weights(self, iteration: int, max_iters: int):
        """
        Update curriculum weights based on training progress.

        NOTE: For grokking study, weights remain UNIFORM throughout training.
        This method is a no-op to maintain API compatibility.

        Args:
            iteration: Current iteration number (unused)
            max_iters: Maximum iterations (unused)
        """
        # No-op: Weights remain constant for grokking study
        # Consistent data distribution is essential for grokking to emerge
        pass

    def _read_line_from_file(self, file_path: Path, line_idx: int, source: str) -> str:
        """
        Read a specific line from a JSONL file (lazy loading with caching).

        Uses linecache for efficient O(1) access after initial read.

        Args:
            file_path: Path to JSONL file
            line_idx: Zero-indexed line number
            source: Data source ('arithmetic', 'arc', 'os_commands', 'python_examples')

        Returns:
            Text string from that line
        """
        # linecache uses 1-indexed lines
        line = linecache.getline(str(file_path), line_idx + 1)

        if not line:
            return ""

        try:
            data = json.loads(line)
            # Different sources have different field names
            if source == 'python_examples':
                return data.get('code', '')
            else:
                return data.get('text', '')
        except json.JSONDecodeError:
            return ""

    def get_batch(self) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Sample a batch according to curriculum weights.

        Returns:
            Tuple of (x, y, level):
                x: Input tensor [batch_size, block_size]
                y: Target tensor [batch_size, block_size]
                level: Curriculum level this batch came from
        """
        # Sample level according to curriculum weights
        level = random.choices(range(6), weights=self.curriculum_weights)[0]

        # Get metadata from this level
        level_metadata = self.levels[level]

        if not level_metadata:
            # Fallback to level 0 if current level is empty
            level = 0
            level_metadata = self.levels[0]

        # Keep trying until we find a text long enough
        max_attempts = 100
        for _ in range(max_attempts):
            # Sample random metadata entry
            metadata = random.choice(level_metadata)

            # Read text on-demand (lazy loading)
            text = self._read_line_from_file(
                metadata['file'],
                metadata['line_idx'],
                metadata['source']
            )

            # Encode to bytes (vocab_size=256)
            data = torch.tensor([ord(c) % self.vocab_size for c in text], dtype=torch.long)

            # Skip if text is too short
            if len(data) < self.block_size + 1:
                continue

            # Create input/target pairs
            # x: input sequence, y: target sequence (shifted by 1)
            ix = torch.randint(len(data) - self.block_size, (self.batch_size,))
            x = torch.stack([data[i:i+self.block_size] for i in ix])
            y = torch.stack([data[i+1:i+self.block_size+1] for i in ix])

            # Move to device
            x, y = x.to(self.device), y.to(self.device)

            # Periodic cache clearing to prevent RAM overflow
            self.batch_count += 1
            if self.batch_count % self.cache_clear_interval == 0:
                linecache.clearcache()

            return x, y, level

        # If we couldn't find a long enough sample, pad the last one
        data = torch.tensor([ord(c) % self.vocab_size for c in text], dtype=torch.long)

        if len(data) < self.block_size + 1:
            # Pad with zeros
            padding = torch.zeros(self.block_size + 1 - len(data), dtype=torch.long)
            data = torch.cat([data, padding])

        x = data[:self.block_size].unsqueeze(0)
        y = data[1:self.block_size+1].unsqueeze(0)

        x, y = x.to(self.device), y.to(self.device)

        return x, y, level

    def evaluate_full_dataset(self, model, max_samples: int = 1000) -> Dict[str, float]:
        """
        Evaluate model on entire unified dataset.

        CRITICAL: Convergence measured on ALL levels, not per-level.

        Args:
            model: BDH model to evaluate
            max_samples: Maximum samples to evaluate (for speed)

        Returns:
            Dictionary with evaluation metrics:
                - total_loss: Loss across entire unified dataset
                - level_losses: Per-level losses (for analysis)
                - convergence: Overall convergence metric
        """
        model.eval()

        total_loss = 0.0
        total_samples = 0
        level_losses = {i: 0.0 for i in range(6)}
        level_counts = {i: 0 for i in range(6)}

        with torch.no_grad():
            # Evaluate samples from all levels
            for level in range(6):
                level_metadata = self.levels[level]

                if not level_metadata:
                    continue

                # Sample subset for speed
                num_to_eval = min(len(level_metadata), max_samples // 6)
                eval_metadata = random.sample(level_metadata, num_to_eval)

                for metadata in eval_metadata:
                    # Read text on-demand (lazy loading)
                    text = self._read_line_from_file(
                        metadata['file'],
                        metadata['line_idx'],
                        metadata['source']
                    )

                    # Encode
                    data = torch.tensor([ord(c) % self.vocab_size for c in text], dtype=torch.long)

                    if len(data) <= self.block_size:
                        continue

                    # Get random subsequence
                    ix = random.randint(0, len(data) - self.block_size - 1)
                    x = data[ix:ix+self.block_size].unsqueeze(0).to(self.device)
                    y = data[ix+1:ix+self.block_size+1].unsqueeze(0).to(self.device)

                    # Forward pass
                    logits, _ = model(x)
                    loss = torch.nn.functional.cross_entropy(
                        logits.view(-1, logits.size(-1)),
                        y.view(-1)
                    )

                    total_loss += loss.item()
                    total_samples += 1
                    level_losses[level] += loss.item()
                    level_counts[level] += 1

        # Calculate averages
        avg_total_loss = total_loss / total_samples if total_samples > 0 else float('inf')

        avg_level_losses = {}
        for level in range(6):
            if level_counts[level] > 0:
                avg_level_losses[level] = level_losses[level] / level_counts[level]
            else:
                avg_level_losses[level] = float('inf')

        model.train()

        return {
            'total_loss': avg_total_loss,
            'level_losses': avg_level_losses,
            'samples_evaluated': total_samples
        }

    def get_curriculum_info(self) -> Dict:
        """
        Get information about current curriculum state.

        Returns:
            Dictionary with curriculum metadata
        """
        return {
            'current_weights': self.curriculum_weights,
            'level_sizes': {i: len(samples) for i, samples in self.levels.items()},
            'total_samples': sum(len(samples) for samples in self.levels.values()),
            'split': self.split
        }


def test_dataloader():
    """Test the UnifiedCurriculumDataLoader."""
    print("\n" + "="*60)
    print("Testing UnifiedCurriculumDataLoader")
    print("="*60)

    # Initialize
    datasets_root = Path("/home/todd/olympus/models/BDH/training-datasets")

    loader = UnifiedCurriculumDataLoader(
        datasets_root=datasets_root,
        batch_size=1,
        block_size=256,
        device='cpu',
        split='train'
    )

    # Test curriculum weights (uniform)
    print("\nCurriculum weights (uniform throughout training):")
    weights = CurriculumWeights.get_weights()
    print(f"  Weights: {weights}")
    print(f"  Sum: {sum(weights):.4f}")
    print(f"  → Equal sampling from all 6 levels")

    # Test batch sampling
    print("\nTesting batch sampling:")
    for i in range(5):
        x, y, level = loader.get_batch()
        print(f"  Batch {i+1}: Level {level}, Shape {x.shape}")

    # Test curriculum info
    print("\nCurriculum info:")
    info = loader.get_curriculum_info()
    print(f"  Current weights: {info['current_weights']}")
    print(f"  Total samples: {info['total_samples']}")
    for level, size in info['level_sizes'].items():
        print(f"    Level {level}: {size} samples")

    print("\n" + "="*60)
    print("✓ UnifiedCurriculumDataLoader Test Complete!")
    print("="*60 + "\n")


if __name__ == "__main__":
    test_dataloader()
