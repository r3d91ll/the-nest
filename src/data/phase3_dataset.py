#!/usr/bin/env python3
"""
Phase 3 Dataset Loader - PostgreSQL Backend

Loads training iterations from PostgreSQL database populated by iteration constructor.

This is the Dataset Primitive for Phase 3 - defines how we transform database
rows into training batches.

IMPORTANT: Uses CharTokenizer with fixed vocabulary order (NOT UTF-8 bytes).
Token IDs are sequential (A=3, B=4), not arbitrary ASCII codes (A=65, B=66).

Created: 2025-11-04
Updated: 2025-11-04 (integrated CharTokenizer)
"""

import torch
from torch.utils.data import Dataset
import psycopg2
import numpy as np
import json
from pathlib import Path
from typing import List, Tuple, Optional
from .char_tokenizer import CharTokenizer


class Phase3Dataset(Dataset):
    """
    PyTorch Dataset for Phase 3 hierarchical curriculum.

    Loads iterations from PostgreSQL and converts to training sequences using
    CharTokenizer with FIXED vocabulary order (sequential token IDs).

    Data Flow:
        PostgreSQL text iterations
            ↓
        CharTokenizer (fixed vocab order)
            ↓
        Sequential token IDs [0-255]
            ↓
        PyTorch tensors (input, target)

    Token Mapping (FIXED, never changes):
        0-2:   Special tokens (<PAD>, <UNK>, <EOS>)
        3-28:  Uppercase letters (A=3, B=4, C=5, ...)
        29-54: Lowercase letters (a=29, b=30, c=31, ...)
        55-64: Digits (0=55, 1=56, ...)
        65+:   Punctuation, whitespace, extended chars

    Args:
        db_name: PostgreSQL database name
        db_user: PostgreSQL user
        db_host: PostgreSQL host (default: Unix socket)
        sequence_length: Length of training sequences (default: 256)
        cache_in_memory: Load all data into RAM (default: True for 10k iters)
        iteration_order_file: Path to fixed iteration order JSON (optional)
    """

    def __init__(self,
                 db_name: str = 'bdh_phase3_pretraining',
                 db_user: str = 'todd',
                 db_host: str = '/var/run/postgresql',
                 sequence_length: int = 256,
                 cache_in_memory: bool = True,
                 iteration_order_file: Optional[str] = None):

        self.db_name = db_name
        self.db_user = db_user
        self.db_host = db_host
        self.sequence_length = sequence_length
        self.cache_in_memory = cache_in_memory
        self.iteration_order_file = iteration_order_file

        # Initialize tokenizer with fixed vocabulary order
        self.tokenizer = CharTokenizer()

        # Connect to database
        self.conn = psycopg2.connect(
            dbname=db_name,
            user=db_user,
            host=db_host
        )

        # Load iteration order (fixed or from database)
        if iteration_order_file:
            print(f"Loading fixed iteration order from: {iteration_order_file}")
            self.iteration_ids, self.iteration_count = self._load_fixed_order(iteration_order_file)
        else:
            print(f"Loading iteration order from database (will shuffle in DataLoader)")
            self.iteration_ids, self.iteration_count = self._load_iteration_ids()

        print(f"Phase3Dataset initialized:")
        print(f"  Database: {db_name}")
        print(f"  Iterations: {self.iteration_count:,}")
        print(f"  Sequence length: {sequence_length}")
        print(f"  Cache in memory: {cache_in_memory}")
        print(f"  Fixed order: {iteration_order_file is not None}")

        # Cache data if requested
        if cache_in_memory:
            print(f"  Loading all iterations into memory...")
            self.cached_data = self._cache_all_iterations()
            print(f"  ✓ Cached {len(self.cached_data):,} iterations")
        else:
            self.cached_data = None

    def _load_iteration_ids(self) -> Tuple[List[int], int]:
        """Load list of iteration IDs from database."""
        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT iteration_id, iteration_number
            FROM iterations
            ORDER BY iteration_number
        """)

        results = cursor.fetchall()
        iteration_ids = [row[0] for row in results]
        cursor.close()

        return iteration_ids, len(iteration_ids)

    def _load_fixed_order(self, order_file: str) -> Tuple[List[int], int]:
        """Load fixed iteration order from JSON file."""
        order_path = Path(order_file)
        if not order_path.is_absolute():
            # Relative paths are resolved from BDH root (not src/data/)
            # src/data/phase3_dataset.py -> src/data/ -> src/ -> BDH_ROOT/
            bdh_root = Path(__file__).parent.parent.parent
            order_path = bdh_root / order_file

        with open(order_path, 'r') as f:
            data = json.load(f)

        iteration_ids = data['iteration_ids']
        print(f"  Loaded {len(iteration_ids):,} iterations (seed: {data['seed']})")

        return iteration_ids, len(iteration_ids)

    def _cache_all_iterations(self) -> List[List[int]]:
        """
        Load all text segments and tokenize with fixed vocabulary order.

        Returns:
            List of token ID sequences (each token in range 0-255)
        """
        cached = []
        cursor = self.conn.cursor()

        for iteration_id in self.iteration_ids:
            # Get text from curriculum table
            cursor.execute("""
                SELECT text
                FROM curriculum
                WHERE id = %s
            """, (iteration_id,))

            result = cursor.fetchone()
            if result:
                text = result[0]
                # Tokenize with fixed vocabulary order (A=3, B=4, not A=65, B=66)
                tokens = self.tokenizer.encode(text)
                cached.append(tokens)
            else:
                # Fallback: empty sequence
                cached.append([])

        cursor.close()
        return cached

    def _load_iteration(self, iteration_id: int) -> List[int]:
        """
        Load single iteration from database (used when not caching).

        Returns:
            List of token IDs (each token in range 0-255)
        """
        cursor = self.conn.cursor()

        cursor.execute("""
            SELECT text
            FROM curriculum
            WHERE id = %s
        """, (iteration_id,))

        result = cursor.fetchone()
        cursor.close()

        if result:
            text = result[0]
            # Tokenize with fixed vocabulary order
            tokens = self.tokenizer.encode(text)
            return tokens
        else:
            return []

    def __len__(self) -> int:
        """Number of training iterations."""
        return self.iteration_count

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Get training example at index.

        Returns:
            (input_seq, target_seq) where:
                input_seq: tensor of token IDs [0-255] (length: sequence_length-1)
                target_seq: input_seq shifted by 1 (next token prediction)

        Token IDs use FIXED vocabulary order (A=3, B=4), not UTF-8 bytes.
        """
        # Load iteration data (already tokenized)
        if self.cache_in_memory:
            tokens = self.cached_data[idx]
        else:
            iteration_id = self.iteration_ids[idx]
            tokens = self._load_iteration(iteration_id)

        # Convert token list to numpy array
        token_array = np.array(tokens, dtype=np.int64)

        # Truncate or pad to sequence_length
        if len(token_array) > self.sequence_length:
            token_array = token_array[:self.sequence_length]
        elif len(token_array) < self.sequence_length:
            # Pad with PAD token (ID=0)
            padding = np.zeros(self.sequence_length - len(token_array), dtype=np.int64)
            token_array = np.concatenate([token_array, padding])

        # Create input and target
        # Input: sequence[:-1], Target: sequence[1:]
        input_seq = torch.from_numpy(token_array[:-1]).long()
        target_seq = torch.from_numpy(token_array[1:]).long()

        return input_seq, target_seq

    def get_arithmetic_primitive(self, idx: int) -> dict:
        """
        Get arithmetic primitive metadata for iteration.

        Useful for analysis and monitoring.
        """
        iteration_id = self.iteration_ids[idx]

        cursor = self.conn.cursor()
        cursor.execute("""
            SELECT
                iteration_number,
                operation_type,
                tracked_char_byte,
                accumulated_count,
                char_occurrence_count,
                operation_result,
                had_overflow,
                went_negative,
                division_floor,
                recovery_action
            FROM iterations
            WHERE iteration_id = %s
        """, (iteration_id,))

        row = cursor.fetchone()
        cursor.close()

        if row is None:
            return None

        return {
            'iteration_number': row[0],
            'operation_type': row[1],
            'tracked_char_byte': row[2],
            'accumulated_count': row[3],
            'char_occurrence_count': row[4],
            'operation_result': row[5],
            'had_overflow': row[6],
            'went_negative': row[7],
            'division_floor': row[8],
            'recovery_action': row[9]
        }

    def close(self):
        """Close database connection."""
        if self.conn and not self.conn.closed:
            self.conn.close()

    def __del__(self):
        """Cleanup on deletion."""
        self.close()


def test_dataset():
    """Test the Phase3Dataset loader."""
    print("Testing Phase3Dataset...")
    print("=" * 70)

    # Create dataset
    dataset = Phase3Dataset(
        db_name='bdh_phase3_pretraining',
        db_user='todd',
        sequence_length=256,
        cache_in_memory=True
    )

    print(f"\nDataset size: {len(dataset):,} iterations")

    # Test first few items
    print("\n=== Testing first 5 iterations ===\n")
    for i in range(5):
        input_seq, target_seq = dataset[i]
        arith = dataset.get_arithmetic_primitive(i)

        print(f"Iteration {i+1}:")
        print(f"  Input shape: {input_seq.shape}")
        print(f"  Target shape: {target_seq.shape}")
        print(f"  Input range: [{input_seq.min()}, {input_seq.max()}]")
        print(f"  Arithmetic: {arith['operation_type']} "
              f"(char {chr(arith['tracked_char_byte'])}, "
              f"N={arith['accumulated_count']} → {arith['operation_result']})")
        print()

    # Test batch loading
    print("=== Testing batch loading ===\n")
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=32, shuffle=True, num_workers=0)

    batch_input, batch_target = next(iter(loader))
    print(f"Batch input shape: {batch_input.shape}")
    print(f"Batch target shape: {batch_target.shape}")
    print(f"Batch input dtype: {batch_input.dtype}")

    print("\n✓ All tests passed")
    print("=" * 70)

    dataset.close()


if __name__ == "__main__":
    test_dataset()
