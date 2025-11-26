#!/usr/bin/env python3
"""
Pre-generate Training Batches

Creates all training batches offline and saves to disk.
Eliminates ALL data loading overhead during training (100% GPU utilization).

Usage:
    python pregenerate_batches.py --data-path path/to/data.txt --output batches.pt --num-batches 20000

Benefits:
- Zero data loading overhead during training
- Deterministic batches (reproducible experiments)
- Can inspect/validate batches before training
- Perfect for baseline experiments

Trade-offs:
- Large disk space (20K batches ~10-20GB)
- No dynamic sampling during training
"""

import argparse
import torch
from pathlib import Path
import sys
from multiprocessing import Pool, cpu_count
from functools import partial

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.utils.smart_batch_loader import SmartBatchLoader


def _generate_batch_worker(batch_idx: int, data_path: Path, block_size: int):
    """
    Worker function to generate a single batch.
    Each worker creates its own SmartBatchLoader instance (separate SQLite connection).

    Args:
        batch_idx: Index of this batch (for progress tracking)
        data_path: Path to training data
        block_size: Sequence length

    Returns:
        Tuple of (batch_idx, x_cpu, y_cpu)
    """
    # Each worker needs its own loader (separate SQLite connection)
    loader = SmartBatchLoader(
        data_path=data_path,
        block_size=block_size,
        device='cpu'
    )

    x, y = loader.get_batch_optimized()

    # Return as CPU tensors
    return (batch_idx, x.cpu().detach(), y.cpu().detach())


def pregenerate_batches(
    data_path: Path,
    output_path: Path,
    num_batches: int,
    block_size: int = 512,
    num_workers: int = None
):
    """
    Pre-generate all training batches and save to disk using parallel workers.

    Args:
        data_path: Path to training data
        output_path: Where to save batches (*.pt file)
        num_batches: Number of batches to generate
        block_size: Sequence length
        num_workers: Number of parallel workers (default: cpu_count())
    """
    if num_workers is None:
        num_workers = cpu_count()

    print(f"Pre-generating {num_batches:,} batches...")
    print(f"Data: {data_path}")
    print(f"Output: {output_path}")
    print(f"Block size: {block_size}")
    print(f"Workers: {num_workers}")
    print()

    # Create worker function with fixed arguments
    worker_fn = partial(_generate_batch_worker, data_path=data_path, block_size=block_size)

    # Generate batches in parallel
    batches = [None] * num_batches  # Pre-allocate list
    completed = 0

    print(f"  Generated {completed:,} / {num_batches:,} batches ({completed/num_batches*100:.1f}%)")

    with Pool(processes=num_workers) as pool:
        # Generate batches in parallel
        for batch_idx, x_cpu, y_cpu in pool.imap_unordered(worker_fn, range(num_batches), chunksize=10):
            batches[batch_idx] = (x_cpu, y_cpu)
            completed += 1

            # Progress update every 100 batches
            if completed % 100 == 0 or completed == num_batches:
                print(f"  Generated {completed:,} / {num_batches:,} batches ({completed/num_batches*100:.1f}%)")

    print()

    # Save to disk
    print(f"Saving batches to {output_path}...")
    torch.save(batches, output_path)

    # Report size
    size_mb = output_path.stat().st_size / 1024**2
    print(f"✓ Saved {num_batches:,} batches ({size_mb:.1f} MB)")
    print()

    # Validate
    print("Validating batches...")
    loaded = torch.load(output_path)
    print(f"  Batches: {len(loaded):,}")
    print(f"  First batch shape: x={loaded[0][0].shape}, y={loaded[0][1].shape}")
    print(f"  Token range: [{loaded[0][0].min()}, {loaded[0][0].max()}]")
    print()
    print("✓ Pre-generation complete!")


def main():
    parser = argparse.ArgumentParser(description='Pre-generate training batches (parallel)')
    parser.add_argument('--data-path', type=Path, required=True,
                        help='Path to training data (training_data.txt)')
    parser.add_argument('--output', type=Path, required=True,
                        help='Output file (*.pt)')
    parser.add_argument('--num-batches', type=int, required=True,
                        help='Number of batches to generate (e.g., 20000 for 1 epoch)')
    parser.add_argument('--block-size', type=int, default=512,
                        help='Sequence length (default: 512)')
    parser.add_argument('--workers', type=int, default=None,
                        help=f'Number of parallel workers (default: {cpu_count()} CPUs)')

    args = parser.parse_args()

    # Validate inputs
    if not args.data_path.exists():
        print(f"Error: Data path not found: {args.data_path}")
        sys.exit(1)

    if args.output.exists():
        response = input(f"Output file exists: {args.output}\nOverwrite? (y/n): ")
        if response.lower() != 'y':
            print("Aborted.")
            sys.exit(0)

    # Generate
    pregenerate_batches(
        data_path=args.data_path,
        output_path=args.output,
        num_batches=args.num_batches,
        block_size=args.block_size,
        num_workers=args.workers
    )


if __name__ == '__main__':
    main()
