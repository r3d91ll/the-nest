#!/usr/bin/env python3
"""
Process ARC Puzzles Dataset

Processes the ARC (Abstraction and Reasoning Corpus) benchmark dataset
and splits it equally across 6 curriculum levels.

Input: /home/todd/olympus/models/BDH/training-datasets/arc/ (already exists)
Output: /home/todd/olympus/models/BDH/training-datasets/arc/processed/

Distribution: 100% of ARC dataset, 1/6 per level (~200 puzzles each)

Created: 2025-11-02
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Tuple

# Paths
BDH_ROOT = Path(__file__).parent.parent
ARC_DIR = BDH_ROOT / "training-datasets" / "arc"
OUTPUT_DIR = ARC_DIR / "processed"


def load_arc_puzzles() -> List[Dict]:
    """
    Load ARC puzzles from JSON files.

    ARC format:
    - Each task has input/output grid pairs for training and test
    - Grids are 2D arrays with values 0-9
    - Already compatible with our encoding

    Returns:
        List of puzzle dictionaries
    """
    puzzles = []

    # Look for ARC data files (training and evaluation)
    arc_files = list(ARC_DIR.glob("**/*.json"))

    if not arc_files:
        print(f"ERROR: No ARC JSON files found in {ARC_DIR}")
        print("Please download ARC dataset first:")
        print("  cd training-datasets/arc")
        print("  wget https://github.com/fchollet/ARC-AGI/archive/refs/heads/master.zip")
        print("  unzip master.zip")
        return []

    for json_file in arc_files:
        try:
            with open(json_file, 'r') as f:
                data = json.load(f)

                # ARC files can be either single tasks or collections
                if isinstance(data, dict):
                    # Single task file or collection
                    for task_id, task_data in data.items():
                        if isinstance(task_data, dict) and 'train' in task_data:
                            puzzles.append({
                                'task_id': task_id,
                                'task_data': task_data,
                                'source_file': json_file.name
                            })
        except json.JSONDecodeError:
            print(f"Warning: Could not parse {json_file}, skipping...")
            continue

    return puzzles


def format_puzzle_for_training(puzzle: Dict) -> Dict:
    """
    Format ARC puzzle for training.

    Converts grid-based puzzle to text representation suitable for
    language model training.

    Args:
        puzzle: Puzzle dictionary with task_id and task_data

    Returns:
        Formatted puzzle dictionary
    """
    task_id = puzzle['task_id']
    task_data = puzzle['task_data']

    # Extract training examples
    train_examples = task_data.get('train', [])

    # Format as text sequences
    text_parts = [f"ARC Puzzle {task_id}:"]

    for idx, example in enumerate(train_examples):
        input_grid = example['input']
        output_grid = example['output']

        # Convert grids to compact string representation
        input_str = grid_to_string(input_grid)
        output_str = grid_to_string(output_grid)

        text_parts.append(f"Example {idx + 1}:")
        text_parts.append(f"Input: {input_str}")
        text_parts.append(f"Output: {output_str}")

    return {
        'task_id': task_id,
        'type': 'arc_puzzle',
        'text': '\n'.join(text_parts),
        'num_examples': len(train_examples),
        'source': puzzle['source_file']
    }


def grid_to_string(grid: List[List[int]]) -> str:
    """
    Convert 2D grid to compact string representation.

    Args:
        grid: 2D array of integers (0-9)

    Returns:
        Compact string representation
    """
    return '|'.join([''.join(map(str, row)) for row in grid])


def distribute_to_levels(puzzles: List[Dict], num_levels: int = 6) -> Dict[int, List[Dict]]:
    """
    Distribute puzzles equally across curriculum levels.

    Args:
        puzzles: List of formatted puzzles
        num_levels: Number of curriculum levels (default 6)

    Returns:
        Dictionary mapping level -> list of puzzles
    """
    # Shuffle for random distribution
    random.shuffle(puzzles)

    # Calculate puzzles per level
    puzzles_per_level = len(puzzles) // num_levels

    distribution = {}
    for level in range(num_levels):
        start_idx = level * puzzles_per_level
        end_idx = start_idx + puzzles_per_level if level < num_levels - 1 else len(puzzles)
        distribution[level] = puzzles[start_idx:end_idx]

    return distribution


def create_train_val_split(puzzles: List[Dict], val_ratio: float = 0.2) -> Tuple[List[Dict], List[Dict]]:
    """
    Split puzzles into train and validation sets.

    Args:
        puzzles: List of puzzles
        val_ratio: Validation set ratio (default 0.2)

    Returns:
        Tuple of (train_puzzles, val_puzzles)
    """
    random.shuffle(puzzles)
    split_idx = int(len(puzzles) * (1 - val_ratio))
    return puzzles[:split_idx], puzzles[split_idx:]


def save_dataset(puzzles: List[Dict], output_file: Path):
    """
    Save dataset to JSONL format.

    Args:
        puzzles: List of puzzle dictionaries
        output_file: Output file path
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        for puzzle in puzzles:
            f.write(json.dumps(puzzle) + '\n')

    print(f"✓ Saved {len(puzzles)} puzzles to {output_file}")


def main():
    """Process ARC puzzles dataset."""
    print("=" * 60)
    print("Processing ARC Puzzles Dataset")
    print("=" * 60)

    # Load ARC puzzles
    print(f"\n1. Loading ARC puzzles from {ARC_DIR}...")
    raw_puzzles = load_arc_puzzles()

    if not raw_puzzles:
        return

    print(f"   Loaded {len(raw_puzzles)} puzzles")

    # Format for training
    print("\n2. Formatting puzzles for training...")
    formatted_puzzles = [format_puzzle_for_training(p) for p in raw_puzzles]
    print(f"   Formatted {len(formatted_puzzles)} puzzles")

    # Distribute to levels
    print("\n3. Distributing puzzles across 6 curriculum levels...")
    level_distribution = distribute_to_levels(formatted_puzzles, num_levels=6)

    for level, puzzles in level_distribution.items():
        print(f"   Level {level}: {len(puzzles)} puzzles")

    # Create train/val splits for each level and save
    print("\n4. Creating train/val splits and saving...")

    all_train = []
    all_val = []
    level_info = {}

    for level in range(6):
        puzzles = level_distribution[level]

        # Add level metadata
        for p in puzzles:
            p['level'] = level

        # Split
        train_puzzles, val_puzzles = create_train_val_split(puzzles, val_ratio=0.2)

        # Save level-specific files
        save_dataset(train_puzzles, OUTPUT_DIR / f"level{level}_train.jsonl")
        save_dataset(val_puzzles, OUTPUT_DIR / f"level{level}_val.jsonl")

        # Accumulate
        all_train.extend(train_puzzles)
        all_val.extend(val_puzzles)

        level_info[str(level)] = {
            'total': len(puzzles),
            'train': len(train_puzzles),
            'val': len(val_puzzles)
        }

    # Save combined files
    print("\n5. Saving combined datasets...")
    save_dataset(all_train, OUTPUT_DIR / "train.jsonl")
    save_dataset(all_val, OUTPUT_DIR / "val.jsonl")

    # Create dataset info
    info = {
        'dataset': 'arc_puzzles',
        'description': '100% of ARC benchmark, distributed equally across 6 levels',
        'total_puzzles': len(formatted_puzzles),
        'train_puzzles': len(all_train),
        'val_puzzles': len(all_val),
        'puzzles_per_level': len(formatted_puzzles) // 6,
        'levels': level_info,
        'split_ratio': 0.8,
        'processed': '2025-11-02'
    }

    with open(OUTPUT_DIR / "dataset_info.json", 'w') as f:
        json.dump(info, f, indent=2)

    print(f"\n✓ Dataset info saved to {OUTPUT_DIR / 'dataset_info.json'}")

    print("\n" + "=" * 60)
    print("✓ ARC Puzzles Processing Complete!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)

    # Show example
    if formatted_puzzles:
        print("\nExample puzzle (truncated):")
        example = formatted_puzzles[0]
        lines = example['text'].split('\n')
        for line in lines[:5]:
            print(f"  {line}")
        if len(lines) > 5:
            print(f"  ... ({len(lines) - 5} more lines)")


if __name__ == "__main__":
    random.seed(42)
    main()
