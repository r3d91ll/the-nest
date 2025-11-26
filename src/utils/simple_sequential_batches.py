#!/usr/bin/env python3
"""
Dead Simple Sequential Batch Generator

Just reads a text file sequentially and chunks it into 512-char batches.
No complicated indexing, no multiprocessing, no temp files.
"""

import torch
import argparse
from pathlib import Path


def generate_simple_batches(data_path: Path, output_path: Path, num_batches: int, block_size: int = 512):
    """
    Read text file sequentially and generate batches.

    Args:
        data_path: Text file to read
        output_path: Where to save batches (.pt file)
        num_batches: How many batches to generate
        block_size: Characters per batch
    """
    print(f"Reading: {data_path}")
    print(f"Output: {output_path}")
    print(f"Generating {num_batches:,} batches ({block_size} chars each)")
    print()

    # Read entire file
    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()

    print(f"Loaded {len(text):,} characters")

    # Convert to UTF-8 bytes (0-255)
    text_bytes = text.encode('utf-8')
    data = torch.tensor(list(text_bytes), dtype=torch.long)

    print(f"Converted to tensor: {len(data):,} tokens")
    print()

    # Generate batches sequentially
    batches_x = []
    batches_y = []

    for i in range(num_batches):
        # Calculate start position (wrap around if needed)
        start_idx = (i * block_size) % (len(data) - block_size - 1)

        # Extract batch
        x = data[start_idx:start_idx + block_size]
        y = data[start_idx + 1:start_idx + block_size + 1]

        batches_x.append(x.unsqueeze(0))  # Add batch dimension
        batches_y.append(y.unsqueeze(0))

        if (i + 1) % 1000 == 0:
            print(f"  Generated {i + 1:,} / {num_batches:,} batches ({(i+1)/num_batches*100:.1f}%)")

    print()
    print("Stacking batches...")

    # Stack into single tensors
    all_x = torch.cat(batches_x, dim=0)  # Shape: (num_batches, block_size)
    all_y = torch.cat(batches_y, dim=0)  # Shape: (num_batches, block_size)

    print(f"  X shape: {all_x.shape}")
    print(f"  Y shape: {all_y.shape}")
    print()

    # Save
    print(f"Saving to {output_path}...")
    torch.save({'x': all_x, 'y': all_y}, output_path)

    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"✓ Saved {num_batches:,} batches ({file_size_mb:.1f} MB)")
    print()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Simple sequential batch generator")
    parser.add_argument("--data-path", type=Path, required=True, help="Input text file")
    parser.add_argument("--output", type=Path, required=True, help="Output .pt file")
    parser.add_argument("--num-batches", type=int, required=True, help="Number of batches")
    parser.add_argument("--block-size", type=int, default=512, help="Batch size (default: 512)")

    args = parser.parse_args()

    generate_simple_batches(args.data_path, args.output, args.num_batches, args.block_size)
