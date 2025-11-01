"""
Minimal Memory Dataloader - Reads from disk on-demand

No pre-loading, minimal memory footprint
"""

import random
import torch
from pathlib import Path
from typing import Tuple
import os

# Balanced domains
DOMAINS = {
    'MATH': '../data/processed/MATH',
    'gsm8k': '../data/processed/gsm8k_balanced',
    'arc': '../data/processed/arc',
    'logic': '../data/processed/logic_reasoning',
    'lsat': '../data/processed/lsat',
    'folio': '../data/processed/folio',
    'mbpp': '../data/processed/mbpp',
    'gutenberg': '../data/processed/gutenberg',
}


class MinimalDataLoader:
    """Reads batches directly from disk"""

    def __init__(self, split='train', seed=42):
        self.split = split
        random.seed(seed)

        # Just store file paths
        self.files = {}
        for name, path in DOMAINS.items():
            fpath = Path(path) / f"{split}.txt"
            if fpath.exists():
                self.files[name] = str(fpath)

        print(f"\nMinimal DataLoader ({split}): {len(self.files)} domains")

    def read_random_chunk(self, filepath: str, chunk_size: int = 256) -> str:
        """Read a random chunk from file"""
        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                # Read file
                content = f.read()

                # Get random position
                max_pos = max(0, len(content) - chunk_size)
                if max_pos == 0:
                    return content[:chunk_size]

                start = random.randint(0, max_pos)
                return content[start:start + chunk_size]
        except:
            return "Error reading file"

    def get_batch(self, batch_size: int, block_size: int = 256):
        """Get a batch by reading from disk"""
        x_list, y_list = [], []

        # Uniform sampling across domains
        domain_names = list(self.files.keys())

        for _ in range(batch_size):
            # Pick random domain
            domain = random.choice(domain_names)
            filepath = self.files[domain]

            # Read random chunk
            text = self.read_random_chunk(filepath, block_size + 1)

            # Tokenize (byte-level)
            tokens = list(text.encode('utf-8', errors='ignore'))[:block_size + 1]

            # Pad if needed
            while len(tokens) < block_size + 1:
                tokens.append(0)

            # Split into x, y
            x = torch.tensor(tokens[:block_size], dtype=torch.long)
            y = torch.tensor(tokens[1:block_size + 1], dtype=torch.long)

            x_list.append(x)
            y_list.append(y)

        return torch.stack(x_list), torch.stack(y_list)


def create_minimal_loader(split='train', batch_size=16, block_size=256, seed=42):
    """Create minimal dataloader"""
    loader = MinimalDataLoader(split=split, seed=seed)

    def get_batch():
        return loader.get_batch(batch_size, block_size)

    return loader, None, get_batch


if __name__ == "__main__":
    print("Testing minimal dataloader...")
    loader, _, get_batch = create_minimal_loader(split='train', batch_size=4, block_size=256)

    x, y = get_batch()
    print(f"Batch shapes: x={x.shape}, y={y.shape}")
    print(f"Memory usage: minimal (reads from disk)")
    print("✓ Minimal dataloader ready!")
