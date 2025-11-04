#!/usr/bin/env python3
"""
Generate Arithmetic Training Dataset

Creates arithmetic problems and solutions for Levels 0-1:
- Level 0: Single-digit operations (addition, subtraction)
- Level 1: Multi-digit operations, multiplication tables, division

Output: /home/todd/olympus/models/BDH/training-datasets/arithmetic/

Created: 2025-11-02
"""

import json
import random
from pathlib import Path
from typing import List, Dict

# Paths
BDH_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = BDH_ROOT / "training-datasets" / "arithmetic"


def generate_level0_problems(num_samples: int = 10000) -> List[Dict[str, str]]:
    """
    Generate Level 0: Single-digit arithmetic.

    Examples:
    - "2 + 3 = 5"
    - "7 - 4 = 3"
    - "What is 5 + 2? Answer: 7"

    Args:
        num_samples: Number of problems to generate

    Returns:
        List of problem dictionaries with 'problem' and 'solution' keys
    """
    problems = []
    operations = ['+', '-']

    for _ in range(num_samples):
        a = random.randint(0, 9)
        b = random.randint(0, 9)
        op = random.choice(operations)

        if op == '+':
            result = a + b
            problem = f"{a} + {b}"
            solution = f"{result}"
        else:  # subtraction
            # Ensure non-negative results for Level 0
            if a < b:
                a, b = b, a
            result = a - b
            problem = f"{a} - {b}"
            solution = f"{result}"

        # Vary the format
        formats = [
            f"{problem} = {solution}",
            f"What is {problem}? Answer: {solution}",
            f"Solve: {problem} = {solution}",
            f"{problem} equals {solution}",
        ]

        problems.append({
            'level': 0,
            'type': 'arithmetic',
            'operation': op,
            'text': random.choice(formats),
            'problem': problem,
            'solution': solution
        })

    return problems


def generate_level1_problems(num_samples: int = 15000) -> List[Dict[str, str]]:
    """
    Generate Level 1: Multi-digit operations, multiplication tables, division.

    Examples:
    - "15 + 23 = 38"
    - "7 × 8 = 56"
    - "24 ÷ 6 = 4"

    Args:
        num_samples: Number of problems to generate

    Returns:
        List of problem dictionaries
    """
    problems = []

    # Multi-digit addition/subtraction (40%)
    for _ in range(int(num_samples * 0.4)):
        a = random.randint(10, 99)
        b = random.randint(10, 99)
        op = random.choice(['+', '-'])

        if op == '+':
            result = a + b
        else:
            if a < b:
                a, b = b, a
            result = a - b

        problem = f"{a} {op} {b}"
        solution = f"{result}"

        formats = [
            f"{problem} = {solution}",
            f"Calculate: {problem} = {solution}",
            f"What is {problem}? Answer: {solution}",
        ]

        problems.append({
            'level': 1,
            'type': 'arithmetic',
            'operation': op,
            'text': random.choice(formats),
            'problem': problem,
            'solution': solution
        })

    # Multiplication tables 1-12 (40%)
    for _ in range(int(num_samples * 0.4)):
        a = random.randint(1, 12)
        b = random.randint(1, 12)
        result = a * b

        problem = f"{a} × {b}"
        solution = f"{result}"

        formats = [
            f"{problem} = {solution}",
            f"{a} times {b} equals {solution}",
            f"What is {a} × {b}? Answer: {solution}",
            f"Multiply: {a} × {b} = {solution}",
        ]

        problems.append({
            'level': 1,
            'type': 'arithmetic',
            'operation': '×',
            'text': random.choice(formats),
            'problem': problem,
            'solution': solution
        })

    # Division (20%)
    for _ in range(int(num_samples * 0.2)):
        # Generate division with whole number results
        b = random.randint(2, 12)
        multiplier = random.randint(1, 12)
        a = b * multiplier
        result = a // b

        problem = f"{a} ÷ {b}"
        solution = f"{result}"

        formats = [
            f"{problem} = {solution}",
            f"{a} divided by {b} equals {solution}",
            f"What is {a} ÷ {b}? Answer: {solution}",
            f"Divide: {a} ÷ {b} = {solution}",
        ]

        problems.append({
            'level': 1,
            'type': 'arithmetic',
            'operation': '÷',
            'text': random.choice(formats),
            'problem': problem,
            'solution': solution
        })

    return problems


def create_train_val_split(problems: List[Dict], val_ratio: float = 0.2):
    """
    Split problems into train and validation sets.

    Args:
        problems: List of problem dictionaries
        val_ratio: Validation set ratio (default 0.2)

    Returns:
        Tuple of (train_problems, val_problems)
    """
    random.shuffle(problems)
    split_idx = int(len(problems) * (1 - val_ratio))
    return problems[:split_idx], problems[split_idx:]


def save_dataset(problems: List[Dict], output_file: Path):
    """
    Save dataset to JSONL format.

    Args:
        problems: List of problem dictionaries
        output_file: Output file path
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        for problem in problems:
            f.write(json.dumps(problem) + '\n')

    print(f"✓ Saved {len(problems)} problems to {output_file}")


def main():
    """Generate arithmetic dataset."""
    print("=" * 60)
    print("Generating Arithmetic Training Dataset")
    print("=" * 60)

    # Generate problems
    print("\n1. Generating Level 0 (single-digit operations)...")
    level0 = generate_level0_problems(num_samples=10000)
    print(f"   Generated {len(level0)} Level 0 problems")

    print("\n2. Generating Level 1 (multi-digit, tables, division)...")
    level1 = generate_level1_problems(num_samples=15000)
    print(f"   Generated {len(level1)} Level 1 problems")

    # Combine all problems
    all_problems = level0 + level1
    print(f"\n3. Total problems: {len(all_problems)}")

    # Create train/val split
    print("\n4. Creating train/val split (80/20)...")
    train_problems, val_problems = create_train_val_split(all_problems, val_ratio=0.2)
    print(f"   Train: {len(train_problems)} problems")
    print(f"   Val:   {len(val_problems)} problems")

    # Save datasets
    print("\n5. Saving datasets...")
    save_dataset(train_problems, OUTPUT_DIR / "train.jsonl")
    save_dataset(val_problems, OUTPUT_DIR / "val.jsonl")

    # Save level-specific files for reference
    save_dataset(level0, OUTPUT_DIR / "level0.jsonl")
    save_dataset(level1, OUTPUT_DIR / "level1.jsonl")

    # Create dataset info file
    info = {
        'dataset': 'arithmetic',
        'levels': [0, 1],
        'level_descriptions': {
            '0': 'Single-digit addition and subtraction',
            '1': 'Multi-digit operations, multiplication tables, division'
        },
        'total_samples': len(all_problems),
        'train_samples': len(train_problems),
        'val_samples': len(val_problems),
        'level0_samples': len(level0),
        'level1_samples': len(level1),
        'split_ratio': 0.8,
        'generated': '2025-11-02'
    }

    with open(OUTPUT_DIR / "dataset_info.json", 'w') as f:
        json.dump(info, f, indent=2)

    print(f"\n✓ Dataset info saved to {OUTPUT_DIR / 'dataset_info.json'}")

    print("\n" + "=" * 60)
    print("✓ Arithmetic Dataset Generation Complete!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)

    # Show examples
    print("\nExample Level 0 problems:")
    for i in range(3):
        print(f"  - {level0[i]['text']}")

    print("\nExample Level 1 problems:")
    for i in range(3):
        print(f"  - {level1[i]['text']}")


if __name__ == "__main__":
    random.seed(42)  # For reproducibility
    main()
