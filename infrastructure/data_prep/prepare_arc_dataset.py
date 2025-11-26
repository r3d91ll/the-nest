"""
Prepare ARC Dataset for BDH Training

ARC (Abstraction and Reasoning Corpus):
- ~400 training tasks
- Each task: demonstration pairs + test cases
- Format: JSON with input/output grids

Serialization Strategy:
1. Convert JSON to readable text format
2. Maintain task boundaries (for Neuron 1763 analysis)
3. Include explicit separators between tasks
4. Target size: ~1-2MB (similar to Shakespeare)

Output:
- training-datasets/arc/train.txt
- training-datasets/arc/val.txt
- training-datasets/arc/task_boundaries.json (for analysis)
"""

import json
import numpy as np
from pathlib import Path
import requests

# Paths
DATASETS_DIR = Path("training-datasets/arc")
DATASETS_DIR.mkdir(parents=True, exist_ok=True)

ARC_REPO_BASE = "https://raw.githubusercontent.com/fchollet/ARC-AGI/master/data"

def download_arc_data():
    """Download ARC dataset from official repo"""
    print("Downloading ARC dataset...")

    datasets = {
        'training': f"{ARC_REPO_BASE}/training",
        'evaluation': f"{ARC_REPO_BASE}/evaluation",
    }

    data = {'training': [], 'evaluation': []}

    for split, base_url in datasets.items():
        print(f"\nFetching {split} set...")

        # Try to get list of tasks
        # ARC has tasks named like: 00d62c1b.json, 0520fde7.json, etc.
        # We'll try common patterns or download the repo

        # For now, let's use a known subset or download the full repo
        print(f"  Note: You may need to clone the ARC repo manually")
        print(f"  Run: git clone https://github.com/fchollet/ARC-AGI.git")
        print(f"  Then copy data/{split}/*.json to {DATASETS_DIR}/{split}/")

    return data

def serialize_grid(grid):
    """Convert grid (list of lists) to readable text"""
    # Each cell is a digit 0-9
    rows = []
    for row in grid:
        rows.append(''.join(str(cell) for cell in row))
    return '\n'.join(rows)

def serialize_task(task_data, task_id):
    """
    Convert single ARC task to text format

    Task structure:
    {
        "train": [{"input": [[...]], "output": [[...]]}],
        "test": [{"input": [[...]], "output": [[...]]}]
    }
    """
    lines = []

    # Task header
    lines.append(f"=== TASK {task_id} ===")
    lines.append("")

    # Training examples
    lines.append("TRAIN:")
    for i, example in enumerate(task_data['train']):
        lines.append(f"  Example {i+1}:")
        lines.append("    Input:")
        for row in serialize_grid(example['input']).split('\n'):
            lines.append(f"      {row}")
        lines.append("    Output:")
        for row in serialize_grid(example['output']).split('\n'):
            lines.append(f"      {row}")
        lines.append("")

    # Test cases
    lines.append("TEST:")
    for i, example in enumerate(task_data['test']):
        lines.append(f"  Case {i+1}:")
        lines.append("    Input:")
        for row in serialize_grid(example['input']).split('\n'):
            lines.append(f"      {row}")
        if 'output' in example:  # Evaluation set has outputs
            lines.append("    Output:")
            for row in serialize_grid(example['output']).split('\n'):
                lines.append(f"      {row}")
        lines.append("")

    lines.append("=== END TASK ===")
    lines.append("")

    return '\n'.join(lines)

def load_arc_tasks_from_disk():
    """Load ARC tasks from downloaded repo"""

    # Check if ARC repo exists
    arc_repo = Path("ARC-AGI")
    if not arc_repo.exists():
        print("\n" + "="*80)
        print("ARC Repository Not Found")
        print("="*80)
        print("\nPlease clone the ARC-AGI repository:")
        print("  cd /home/todd/olympus/models/BDH")
        print("  git clone https://github.com/fchollet/ARC-AGI.git")
        print("\nOr download manually from:")
        print("  https://github.com/fchollet/ARC-AGI")
        print("="*80)
        return None, None

    # Load training tasks
    training_dir = arc_repo / "data" / "training"
    evaluation_dir = arc_repo / "data" / "evaluation"

    training_tasks = {}
    evaluation_tasks = {}

    if training_dir.exists():
        print(f"\nLoading training tasks from {training_dir}...")
        for task_file in sorted(training_dir.glob("*.json")):
            task_id = task_file.stem
            with open(task_file, 'r') as f:
                training_tasks[task_id] = json.load(f)
        print(f"  ✓ Loaded {len(training_tasks)} training tasks")

    if evaluation_dir.exists():
        print(f"\nLoading evaluation tasks from {evaluation_dir}...")
        for task_file in sorted(evaluation_dir.glob("*.json")):
            task_id = task_file.stem
            with open(task_file, 'r') as f:
                evaluation_tasks[task_id] = json.load(f)
        print(f"  ✓ Loaded {len(evaluation_tasks)} evaluation tasks")

    return training_tasks, evaluation_tasks

def create_training_file(tasks, output_path, task_boundaries_path):
    """
    Create training file from ARC tasks

    Saves:
    - Text file for BDH training
    - JSON file with task boundary positions (for analysis)
    """
    print(f"\nCreating training file: {output_path}")

    text_parts = []
    boundaries = []
    current_pos = 0

    for task_id in sorted(tasks.keys()):
        task_text = serialize_task(tasks[task_id], task_id)
        text_parts.append(task_text)

        # Record boundary
        boundaries.append({
            'task_id': task_id,
            'start_byte': current_pos,
            'end_byte': current_pos + len(task_text.encode('utf-8')),
            'start_char': len(''.join(text_parts[:-1])),
            'end_char': len(''.join(text_parts)),
        })

        current_pos += len(task_text.encode('utf-8'))

    # Write training file
    full_text = ''.join(text_parts)
    with open(output_path, 'w') as f:
        f.write(full_text)

    print(f"  ✓ Wrote {len(full_text)} characters ({len(full_text.encode('utf-8'))} bytes)")
    print(f"  ✓ {len(boundaries)} task boundaries")

    # Write boundaries
    with open(task_boundaries_path, 'w') as f:
        json.dump(boundaries, f, indent=2)

    print(f"  ✓ Boundaries saved to {task_boundaries_path}")

    return full_text, boundaries

def main():
    print("="*80)
    print("ARC Dataset Preparation for BDH")
    print("="*80)

    # Load tasks
    training_tasks, evaluation_tasks = load_arc_tasks_from_disk()

    if training_tasks is None:
        return

    # Create training file (use training set)
    train_file = DATASETS_DIR / "train.txt"
    train_boundaries = DATASETS_DIR / "train_boundaries.json"

    train_text, train_bounds = create_training_file(
        training_tasks,
        train_file,
        train_boundaries
    )

    # Create validation file (use evaluation set)
    if evaluation_tasks:
        val_file = DATASETS_DIR / "val.txt"
        val_boundaries = DATASETS_DIR / "val_boundaries.json"

        val_text, val_bounds = create_training_file(
            evaluation_tasks,
            val_file,
            val_boundaries
        )

    # Summary
    print("\n" + "="*80)
    print("Dataset Summary")
    print("="*80)
    print(f"\nTraining:")
    print(f"  Tasks: {len(training_tasks)}")
    print(f"  Size: {len(train_text.encode('utf-8')) / 1024:.1f} KB")
    print(f"  File: {train_file}")

    if evaluation_tasks:
        print(f"\nValidation:")
        print(f"  Tasks: {len(evaluation_tasks)}")
        print(f"  Size: {len(val_text.encode('utf-8')) / 1024:.1f} KB")
        print(f"  File: {val_file}")

    # Show sample
    print("\n" + "="*80)
    print("Sample Task")
    print("="*80)
    sample_task_id = list(training_tasks.keys())[0]
    sample_text = serialize_task(training_tasks[sample_task_id], sample_task_id)
    print(sample_text[:500] + "..." if len(sample_text) > 500 else sample_text)

    print("\n" + "="*80)
    print("Preparation Complete!")
    print("="*80)
    print("\nNext Steps:")
    print("  1. Train BDH on ARC dataset:")
    print("     python train_instrumented_arc.py")
    print("\n  2. Run analysis pipeline:")
    print("     python experiments/1_analyze_hebbian_patterns.py --dataset arc")
    print("\n  3. Compare to Shakespeare baseline:")
    print("     python compare_datasets.py")

if __name__ == '__main__':
    main()
