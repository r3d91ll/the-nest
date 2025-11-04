#!/usr/bin/env python3
"""
Unified Multimodal DataLoader - NO CURRICULUM LEVELS

Simple uniform sampling from all modalities:
- Text (arithmetic, python, ARC)
- Audio (spectrograms, transcripts, phonetics)
- Image (captions)

Each batch randomly samples from one of 7 sources with equal probability.
NO progressive curriculum, NO level shifting, just UNIFORM distribution.

Created: 2025-11-02
"""

import json
import random
import torch
import linecache
from pathlib import Path
from typing import List, Dict, Tuple
from dataclasses import dataclass


@dataclass
class DataSource:
    """Single data source (JSONL file)."""
    path: Path
    modality: str  # 'text', 'audio', 'image', 'phonetic'
    name: str
    line_count: int = 0

    def __post_init__(self):
        """Count lines in file."""
        if self.path.exists():
            with open(self.path) as f:
                self.line_count = sum(1 for _ in f)


class UnifiedMultimodalDataLoader:
    """
    Simple uniform multimodal dataloader.

    Samples batches uniformly from all 7 data sources.
    NO curriculum, NO levels, just equal probability sampling.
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
        Initialize unified multimodal dataloader.

        Args:
            datasets_root: Root directory containing all datasets
            batch_size: Batch size for training
            block_size: Context window size
            device: Device to load tensors on
            split: 'train' or 'val' (currently only train supported)
            vocab_size: Vocabulary size (256 for byte-level)
        """
        self.datasets_root = Path(datasets_root)
        self.batch_size = batch_size
        self.block_size = block_size
        self.device = device
        self.split = split
        self.vocab_size = vocab_size

        # Track batches for periodic cache clearing
        self.batch_count = 0
        self.cache_clear_interval = 100

        # Load all data sources
        print(f"\n{'='*70}")
        print(f"Loading Unified Multimodal Dataset ({split} split)")
        print(f"{'='*70}")

        self.sources = self._load_all_sources()

        total_samples = sum(s.line_count for s in self.sources)
        print(f"\n✓ Total dataset: {total_samples:,} samples across {len(self.sources)} sources")
        print(f"✓ Uniform sampling: 1/{len(self.sources)} probability per source")
        print(f"{'='*70}\n")

    def __del__(self):
        """Clean up linecache on destruction."""
        linecache.clearcache()

    def _load_all_sources(self) -> List[DataSource]:
        """
        Load all available data sources.

        Returns:
            List of DataSource objects
        """
        sources = []

        # Text sources
        text_sources = [
            ('arithmetic/level0.jsonl', 'arithmetic'),
            ('arithmetic/level1.jsonl', 'arithmetic'),
            ('python_examples/level2.jsonl', 'python'),
            ('python_examples/level3.jsonl', 'python'),
            ('python_examples/level4.jsonl', 'python'),
            ('python_examples/level5.jsonl', 'python'),
        ]

        for path, name in text_sources:
            full_path = self.datasets_root / path
            if full_path.exists():
                source = DataSource(full_path, 'text', name)
                sources.append(source)
                print(f"  ✓ Text/{name}: {source.line_count:,} samples")

        # Audio sources
        audio_sources = [
            ('audio/esc50_spectrograms.jsonl', 'esc50'),
            ('audio/librispeech_transcripts.jsonl', 'librispeech'),
            ('audio/phonetic_pronunciations.jsonl', 'phonetics'),
        ]

        for path, name in audio_sources:
            full_path = self.datasets_root / path
            if full_path.exists():
                source = DataSource(full_path, 'audio', name)
                sources.append(source)
                print(f"  ✓ Audio/{name}: {source.line_count:,} samples")

        # Image sources
        image_sources = [
            ('image/coco_captions.jsonl', 'coco'),
        ]

        for path, name in image_sources:
            full_path = self.datasets_root / path
            if full_path.exists():
                source = DataSource(full_path, 'image', name)
                sources.append(source)
                print(f"  ✓ Image/{name}: {source.line_count:,} samples")

        if not sources:
            raise ValueError(f"No data sources found in {self.datasets_root}")

        return sources

    def _read_line_from_source(self, source: DataSource, line_idx: int) -> str:
        """
        Read a specific line from a data source (lazy loading with caching).

        Args:
            source: DataSource to read from
            line_idx: Zero-indexed line number

        Returns:
            Text string from that line
        """
        # linecache uses 1-indexed lines
        line = linecache.getline(str(source.path), line_idx + 1)

        if not line:
            return ""

        try:
            data = json.loads(line)
            return data.get('text', '')
        except json.JSONDecodeError:
            return ""

    def get_batch(self) -> Tuple[torch.Tensor, torch.Tensor, str]:
        """
        Sample a batch with uniform probability across all sources.

        Returns:
            Tuple of (x, y, modality):
                x: Input tensor [batch_size, block_size]
                y: Target tensor [batch_size, block_size]
                modality: Which modality this batch came from
        """
        # Sample source uniformly
        source = random.choice(self.sources)

        # Keep trying until we find text long enough
        max_attempts = 100
        for _ in range(max_attempts):
            # Sample random line from this source
            line_idx = random.randint(0, source.line_count - 1)

            # Read text on-demand
            text = self._read_line_from_source(source, line_idx)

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

            return x, y, source.modality

        # If we couldn't find long enough sample, pad the last one
        data = torch.tensor([ord(c) % self.vocab_size for c in text], dtype=torch.long)

        if len(data) < self.block_size + 1:
            padding = torch.zeros(self.block_size + 1 - len(data), dtype=torch.long)
            data = torch.cat([data, padding])

        x = data[:self.block_size].unsqueeze(0)
        y = data[1:self.block_size+1].unsqueeze(0)

        x, y = x.to(self.device), y.to(self.device)

        return x, y, source.modality

    def get_modality_info(self) -> Dict:
        """
        Get information about modality distribution.

        Returns:
            Dictionary with modality metadata
        """
        modality_counts = {}
        for source in self.sources:
            if source.modality not in modality_counts:
                modality_counts[source.modality] = 0
            modality_counts[source.modality] += source.line_count

        return {
            'sources': len(self.sources),
            'total_samples': sum(s.line_count for s in self.sources),
            'modality_distribution': modality_counts,
            'split': self.split
        }


def test_dataloader():
    """Test the UnifiedMultimodalDataLoader."""
    print("\n" + "="*70)
    print("Testing UnifiedMultimodalDataLoader")
    print("="*70)

    datasets_root = Path("/home/todd/olympus/models/BDH/training-datasets")

    loader = UnifiedMultimodalDataLoader(
        datasets_root=datasets_root,
        batch_size=1,
        block_size=256,
        device='cpu',
        split='train'
    )

    # Test batch sampling
    print("\nTesting batch sampling:")
    modality_counts = {}
    for i in range(20):
        x, y, modality = loader.get_batch()
        modality_counts[modality] = modality_counts.get(modality, 0) + 1
        print(f"  Batch {i+1}: {modality:10s} | Shape {x.shape}")

    # Show distribution
    print("\nModality distribution in 20 samples:")
    for modality, count in sorted(modality_counts.items()):
        print(f"  {modality}: {count} batches")

    # Show dataset info
    print("\nDataset info:")
    info = loader.get_modality_info()
    print(f"  Total sources: {info['sources']}")
    print(f"  Total samples: {info['total_samples']:,}")
    for modality, count in info['modality_distribution'].items():
        print(f"    {modality}: {count:,} samples")

    print("\n" + "="*70)
    print("✓ UnifiedMultimodalDataLoader Test Complete!")
    print("="*70 + "\n")


if __name__ == "__main__":
    test_dataloader()
