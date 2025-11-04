#!/usr/bin/env python3
"""
Generate Fixed Iteration Order

Pre-generates the training iteration order for controlled experiments.
Both GPU 0 (spiral) and GPU 1 (random) will use the SAME iteration order,
ensuring apples-to-apples comparison.

Created: 2025-11-04
"""

import json
import numpy as np
import psycopg2
from pathlib import Path


def generate_fixed_order(db_name='bdh_phase3_pretraining',
                         db_user='todd',
                         db_host='/var/run/postgresql',
                         seed=42,
                         output_file='iteration_order.json'):
    """
    Generate fixed iteration order for training.

    Steps:
        1. Load all iteration IDs from database
        2. Shuffle with fixed seed
        3. Save to JSON file
        4. Both experiments will load this file

    Args:
        db_name: PostgreSQL database name
        db_user: Database user
        db_host: Database host
        seed: Random seed for reproducibility
        output_file: Output filename

    Returns:
        List of iteration IDs in shuffled order
    """
    print("=" * 70)
    print("Generating Fixed Iteration Order")
    print("=" * 70)
    print()

    # Connect to database
    print(f"Connecting to database: {db_name}")
    conn = psycopg2.connect(
        dbname=db_name,
        user=db_user,
        host=db_host
    )

    # Load iteration IDs
    cursor = conn.cursor()
    cursor.execute("""
        SELECT iteration_id, iteration_number
        FROM iterations
        ORDER BY iteration_number
    """)

    results = cursor.fetchall()
    iteration_ids = [row[0] for row in results]

    print(f"Loaded {len(iteration_ids):,} iterations")

    # Shuffle with fixed seed
    print(f"Shuffling with seed: {seed}")
    rng = np.random.RandomState(seed)
    shuffled_ids = iteration_ids.copy()
    rng.shuffle(shuffled_ids)

    # Verify shuffle
    print(f"  Original first 5: {iteration_ids[:5]}")
    print(f"  Shuffled first 5: {shuffled_ids[:5]}")

    # Save to JSON
    output_path = Path(__file__).parent / output_file
    with open(output_path, 'w') as f:
        json.dump({
            'seed': seed,
            'total_iterations': len(shuffled_ids),
            'iteration_ids': shuffled_ids
        }, f, indent=2)

    print()
    print(f"✓ Saved to: {output_path}")
    print(f"  Total iterations: {len(shuffled_ids):,}")
    print(f"  Seed: {seed}")
    print()
    print("Both experiments (spiral and random) will use this order.")
    print("=" * 70)

    cursor.close()
    conn.close()

    return shuffled_ids


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate fixed iteration order")
    parser.add_argument('--seed', type=int, default=42, help='Random seed')
    parser.add_argument('--output', type=str, default='iteration_order.json', help='Output file')

    args = parser.parse_args()

    generate_fixed_order(seed=args.seed, output_file=args.output)
