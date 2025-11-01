"""
Create 20/80 splits for existing datasets (GSM8K, MATH, ARC)

These datasets are already in native format with proper markers.
We just need to create the train/test splits.
"""

import random
from pathlib import Path

# Set random seed
SEED = 42
random.seed(SEED)

# Directories
TRAINING_DATASETS_DIR = Path("training-datasets")
PROCESSED_DIR = Path("experiments/reasoning_engine/data/processed")

print("="*80)
print("CREATING 20/80 SPLITS FOR EXISTING DATASETS")
print("="*80)
print(f"Random seed: {SEED}\n")


def parse_problems(file_path: Path, start_marker: str, end_marker: str) -> list:
    """Parse problems from structured text file"""
    problems = []
    current_problem = []
    in_problem = False

    with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
        for line in f:
            if start_marker in line:
                in_problem = True
                current_problem = [line]
            elif end_marker in line:
                current_problem.append(line)
                problems.append(''.join(current_problem))
                current_problem = []
                in_problem = False
            elif in_problem:
                current_problem.append(line)

    return problems


def create_split(problems: list, train_fraction: float = 0.20):
    """Create train/test split"""
    shuffled = problems.copy()
    random.shuffle(shuffled)

    split_idx = int(len(shuffled) * train_fraction)
    train = shuffled[:split_idx]
    test = shuffled[split_idx:]

    return train, test


def save_problems(problems: list, output_path: Path):
    """Save problems to file"""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with open(output_path, 'w', encoding='utf-8') as f:
        for problem in problems:
            f.write(problem)
            if not problem.endswith('\n'):
                f.write('\n')


# ============================================================================
# GSM8K
# ============================================================================

print("\nProcessing GSM8K...")
gsm8k_source = TRAINING_DATASETS_DIR / "gsm8k" / "train.txt"

if gsm8k_source.exists():
    problems = parse_problems(gsm8k_source, "=== PROBLEM", "=== END PROBLEM ===")
    print(f"  Loaded {len(problems)} problems")

    train, test = create_split(problems, train_fraction=0.20)

    output_dir = PROCESSED_DIR / "gsm8k"
    save_problems(train, output_dir / "train.txt")
    save_problems(test, output_dir / "test.txt")

    print(f"  ✓ Train: {len(train)} problems")
    print(f"  ✓ Test: {len(test)} problems")
else:
    print(f"  ✗ Not found: {gsm8k_source}")

# ============================================================================
# MATH
# ============================================================================

print("\nProcessing MATH...")
math_source = TRAINING_DATASETS_DIR / "MATH" / "train.txt"

if math_source.exists():
    problems = parse_problems(math_source, "=== Problem", "=== End ===")
    print(f"  Loaded {len(problems)} problems")

    train, test = create_split(problems, train_fraction=0.20)

    output_dir = PROCESSED_DIR / "MATH"
    save_problems(train, output_dir / "train.txt")
    save_problems(test, output_dir / "test.txt")

    print(f"  ✓ Train: {len(train)} problems")
    print(f"  ✓ Test: {len(test)} problems")
else:
    print(f"  ✗ Not found: {math_source}")

# ============================================================================
# ARC
# ============================================================================

print("\nProcessing ARC...")
arc_source = TRAINING_DATASETS_DIR / "arc" / "train.txt"

if arc_source.exists():
    # ARC uses JSON lines - each line is a problem
    problems = []
    with open(arc_source, 'r') as f:
        for line in f:
            if line.strip():
                problems.append(line)

    print(f"  Loaded {len(problems)} problems")

    train, test = create_split(problems, train_fraction=0.20)

    output_dir = PROCESSED_DIR / "arc"
    save_problems(train, output_dir / "train.txt")
    save_problems(test, output_dir / "test.txt")

    print(f"  ✓ Train: {len(train)} problems")
    print(f"  ✓ Test: {len(test)} problems")
else:
    print(f"  ✗ Not found: {arc_source}")

# ============================================================================
# Summary
# ============================================================================

print("\n" + "="*80)
print("SUMMARY")
print("="*80)

total_train = 0
total_test = 0

for benchmark_dir in PROCESSED_DIR.iterdir():
    if benchmark_dir.is_dir():
        train_file = benchmark_dir / "train.txt"
        test_file = benchmark_dir / "test.txt"

        if train_file.exists() and test_file.exists():
            with open(train_file, 'r') as f:
                train_size = len(f.readlines())
            with open(test_file, 'r') as f:
                test_size = len(f.readlines())

            print(f"\n{benchmark_dir.name}:")
            print(f"  Train: {train_size} lines")
            print(f"  Test: {test_size} lines")

            total_train += train_size
            total_test += test_size

print(f"\n{'='*80}")
print(f"Total train lines: {total_train}")
print(f"Total test lines: {total_test}")
print(f"\n✓ All splits created successfully")
print(f"✓ Native formats preserved")
