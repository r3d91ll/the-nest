#!/usr/bin/env python3
"""
Pre-generate Training Batches (FIXED)

CRITICAL FIX: Seeds each worker with unique starting position to prevent overlap.

Previous bug: All parallel workers started at position 0, causing:
- Every batch starting with "I play the piano" instruction
- Severe overfitting to this one example
- Training spikes every 20K iterations when looping back to batch 0

New behavior:
- Worker N starts at position N * (total_entries // num_batches)
- Each worker generates from unique slice of dataset
- No overlap between batches
- Proper data distribution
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


def _generate_batch_worker_fixed(
    batch_idx: int,
    data_path: Path,
    block_size: int,
    total_entries: int,
    num_batches: int
):
    """
    Worker function to generate a single batch with UNIQUE starting position.

    CRITICAL FIX: Each batch gets a unique starting position based on batch_idx.
    This prevents all workers from starting at position 0.

    Args:
        batch_idx: Index of this batch (for progress AND starting position)
        data_path: Path to training data
        block_size: Sequence length
        total_entries: Total number of entries in dataset
        num_batches: Total batches to generate

    Returns:
        Tuple of (batch_idx, x_cpu, y_cpu)
    """
    # Each worker needs its own loader (separate SQLite connection)
    loader = SmartBatchLoader(
        data_path=data_path,
        block_size=block_size,
        device='cpu'
    )

    # CRITICAL FIX: Set unique starting position for this batch
    # Distribute batches evenly across the dataset
    starting_position = (batch_idx * total_entries) // num_batches

    # Override the loader's current_position
    loader.current_position = starting_position

    x, y = loader.get_batch_optimized()

    # Return as CPU tensors
    return (batch_idx, x.cpu().detach(), y.cpu().detach())


def pregenerate_batches_fixed(
    data_path: Path,
    output_path: Path,
    num_batches: int,
    block_size: int = 512,
    num_workers: int = None
):
    """
    Pre-generate all training batches with proper distribution (FIXED).

    CRITICAL FIX: Each worker starts at a different position to prevent overlap.

    Args:
        data_path: Path to training data
        output_path: Where to save batches (*.pt file)
        num_batches: Number of batches to generate
        block_size: Sequence length
        num_workers: Number of parallel workers (default: cpu_count())
    """
    if num_workers is None:
        num_workers = cpu_count()

    print(f"Pre-generating {num_batches:,} batches (FIXED - no overlap)...")
    print(f"Data: {data_path}")
    print(f"Output: {output_path}")
    print(f"Block size: {block_size}")
    print(f"Workers: {num_workers}")
    print()

    # Get total entries count (needed for position distribution)
    print("Counting dataset entries...")
    temp_loader = SmartBatchLoader(
        data_path=data_path,
        block_size=block_size,
        device='cpu'
    )
    _, total_entries, _ = temp_loader.get_progress()
    print(f"  Total entries: {total_entries:,}")
    print(f"  Batches per entry: {num_batches / total_entries:.2f}x")
    print()

    # Create worker function with fixed arguments
    worker_fn = partial(
        _generate_batch_worker_fixed,
        data_path=data_path,
        block_size=block_size,
        total_entries=total_entries,
        num_batches=num_batches
    )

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

    # Validate uniqueness
    print("Validating batch uniqueness...")
    first_chars = set()
    duplicates = 0
    for i, (x, y) in enumerate(batches[:min(1000, len(batches))]):  # Check first 1000
        # Get first 100 chars as signature
        signature = ''.join(chr(max(0, min(255, t.item()))) for t in x[0, :100])
        if signature in first_chars:
            duplicates += 1
        first_chars.add(signature)

    print(f"  Checked {min(1000, len(batches))} batches")
    print(f"  Unique signatures: {len(first_chars)}")
    print(f"  Duplicates: {duplicates}")
    if duplicates > len(batches) * 0.01:  # More than 1% duplicates
        print(f"  ⚠️  WARNING: High duplicate rate! May indicate issues.")
    else:
        print(f"  ✓ Batch diversity looks good")
    print()

    # Save to disk
    print(f"Saving batches to {output_path}...")
    torch.save(batches, output_path)

    # Report size
    size_mb = output_path.stat().st_size / 1024**2
    print(f"✓ Saved {num_batches:,} batches ({size_mb:.1f} MB)")
    print()

    # Validate
    print("Validating saved batches...")
    loaded = torch.load(output_path)
    print(f"  Batches: {len(loaded):,}")
    print(f"  First batch shape: x={loaded[0][0].shape}, y={loaded[0][1].shape}")
    print(f"  Token range: [{loaded[0][0].min()}, {loaded[0][0].max()}]")

    # Show first few batches' starting text
    print("\nFirst 3 batches preview:")
    for i in range(min(3, len(loaded))):
        x, y = loaded[i]
        text = ''.join(chr(max(0, min(255, t.item()))) for t in x[0, :60])
        print(f"  Batch {i}: {repr(text)}...")

    print()
    print("✓ Pre-generation complete (FIXED)!")


def main():
    parser = argparse.ArgumentParser(description='Pre-generate training batches (FIXED - no overlap)')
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
    pregenerate_batches_fixed(
        data_path=args.data_path,
        output_path=args.output,
        num_batches=args.num_batches,
        block_size=args.block_size,
        num_workers=args.workers
    )


if __name__ == '__main__':
    main()
