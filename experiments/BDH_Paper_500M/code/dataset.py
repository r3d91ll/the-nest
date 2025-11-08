#!/usr/bin/env python3
"""
Phase Dataset Loader for BDH Pre-training

Loads curriculum JSONL files and provides batches for training.
For pre-training, we use 100% of the data (no train/val split).
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import torch
import numpy as np


class PhaseDataset:
    """
    Dataset loader for a single curriculum phase.

    For pre-training: Uses 100% of curriculum data.
    Shuffles data each epoch for variety.
    """

    def __init__(
        self,
        phase_file: Path,
        block_size: int = 256,
        batch_size: int = 1,
        device: str = 'cuda',
        seed: int = 42
    ):
        """
        Initialize phase dataset.

        Args:
            phase_file: Path to phase curriculum JSONL file
            block_size: Sequence length for training
            batch_size: Number of sequences per batch
            device: 'cuda' or 'cpu'
            seed: Random seed for shuffling
        """
        self.phase_file = Path(phase_file)
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        self.seed = seed

        # Load all examples
        self.examples = self._load_jsonl(phase_file)
        print(f"Loaded {len(self.examples)} examples from {phase_file.name}")

        # Concatenate all text
        self.data = self._concatenate_examples()
        print(f"Total tokens: {len(self.data):,}")

        # Initialize iteration state
        self.current_position = 0
        self.epoch = 0

        # Set random seed
        random.seed(seed)
        np.random.seed(seed)

    def _load_jsonl(self, filepath: Path) -> List[str]:
        """Load JSONL file and extract text."""
        examples = []

        if not filepath.exists():
            raise FileNotFoundError(f"Curriculum file not found: {filepath}")

        with open(filepath, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    data = json.loads(line.strip())
                    text = data.get('text', '')
                    if text:
                        examples.append(text)
                except json.JSONDecodeError as e:
                    print(f"Warning: Skipping invalid JSON at line {line_num}: {e}")
                    continue

        if not examples:
            raise ValueError(f"No valid examples found in {filepath}")

        return examples

    def _concatenate_examples(self) -> torch.Tensor:
        """
        Concatenate all examples into single token stream.

        Uses byte-level encoding (0-255).
        """
        # Join with newlines between examples
        full_text = '\n'.join(self.examples)

        # Byte-level encoding
        tokens = torch.tensor([ord(c) for c in full_text], dtype=torch.long)

        return tokens

    def get_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get next batch of data.

        Returns:
            (inputs, targets) where targets are inputs shifted by 1
            inputs: (batch_size, block_size)
            targets: (batch_size, block_size)
        """
        # Check if we need to wrap around
        if self.current_position + self.block_size + 1 > len(self.data):
            self.current_position = 0
            self.epoch += 1
            print(f"  Completed epoch {self.epoch}")

        # Sample starting positions
        ix = []
        for _ in range(self.batch_size):
            # Ensure we don't go past end
            max_start = len(self.data) - self.block_size - 1
            start_pos = min(self.current_position, max_start)
            ix.append(start_pos)
            self.current_position += self.block_size

        # Extract sequences
        x = torch.stack([self.data[i:i+self.block_size] for i in ix])
        y = torch.stack([self.data[i+1:i+self.block_size+1] for i in ix])

        # Move to device
        x = x.to(self.device)
        y = y.to(self.device)

        return x, y

    def get_stats(self) -> Dict:
        """Get dataset statistics."""
        return {
            'num_examples': len(self.examples),
            'total_tokens': len(self.data),
            'block_size': self.block_size,
            'batch_size': self.batch_size,
            'current_epoch': self.epoch,
            'current_position': self.current_position,
            'progress_pct': (self.current_position / len(self.data)) * 100
        }


class MultiPhaseDataset:
    """
    Manager for multiple curriculum phases.

    Switches between phases based on convergence criteria.
    """

    def __init__(
        self,
        phase_files: Dict[int, Path],
        block_size: int = 256,
        batch_size: int = 1,
        device: str = 'cuda',
        seed: int = 42
    ):
        """
        Initialize multi-phase dataset.

        Args:
            phase_files: Dict mapping phase number to curriculum file
                         {1: Path("phase1/curriculum.jsonl"), ...}
            block_size: Sequence length
            batch_size: Batch size
            device: 'cuda' or 'cpu'
            seed: Random seed
        """
        self.phase_files = phase_files
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        self.seed = seed

        # Current phase
        self.current_phase = 1

        # Load first phase
        self.current_dataset = PhaseDataset(
            phase_file=phase_files[1],
            block_size=block_size,
            batch_size=batch_size,
            device=device,
            seed=seed
        )

        print(f"Initialized with Phase {self.current_phase}")

    def switch_phase(self, new_phase: int):
        """
        Switch to a new curriculum phase.

        Args:
            new_phase: Phase number (1, 2, or 3)
        """
        if new_phase not in self.phase_files:
            raise ValueError(f"Phase {new_phase} not available. Valid phases: {list(self.phase_files.keys())}")

        if new_phase == self.current_phase:
            print(f"Already on Phase {new_phase}, skipping switch")
            return

        print(f"\n{'='*80}")
        print(f"PHASE TRANSITION: {self.current_phase} → {new_phase}")
        print(f"{'='*80}\n")

        # Load new phase dataset
        self.current_dataset = PhaseDataset(
            phase_file=self.phase_files[new_phase],
            block_size=self.block_size,
            batch_size=self.batch_size,
            device=self.device,
            seed=self.seed + new_phase  # Different seed per phase
        )

        self.current_phase = new_phase
        print(f"Switched to Phase {new_phase}")

    def get_batch(self) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """
        Get next batch from current phase.

        Returns:
            (inputs, targets, current_phase)
        """
        x, y = self.current_dataset.get_batch()
        return x, y, self.current_phase

    def get_stats(self) -> Dict:
        """Get statistics for current phase."""
        stats = self.current_dataset.get_stats()
        stats['current_phase'] = self.current_phase
        return stats


def test_dataset():
    """Test dataset loading."""
    print("Testing PhaseDataset...")

    # Test paths
    phase1_file = Path("../data/phase1/curriculum.jsonl")

    if not phase1_file.exists():
        print(f"Error: {phase1_file} not found")
        print("Run curriculum composers first:")
        print("  cd /home/todd/olympus/models/BDH/training-datasets/pedagogies/experiments/three_phase_elementary")
        print("  python3 compose_phase1.py")
        return

    # Create dataset
    dataset = PhaseDataset(
        phase_file=phase1_file,
        block_size=256,
        batch_size=2,
        device='cpu'
    )

    # Get a batch
    x, y = dataset.get_batch()

    print(f"\nBatch shapes:")
    print(f"  x: {x.shape}")
    print(f"  y: {y.shape}")

    print(f"\nDataset stats:")
    stats = dataset.get_stats()
    for key, value in stats.items():
        print(f"  {key}: {value}")

    print("\n✓ Dataset test passed")


if __name__ == "__main__":
    test_dataset()
