"""
Prepare MATH Dataset for BDH Training

MATH:
- Competition mathematics problems
- 12,500 challenging problems across 7 subjects
- Algebra, Counting & Probability, Geometry, etc.
- Chain-of-thought solutions included
- From: hendrycks/competition_math on HuggingFace

Output:
- training-datasets/math/train.txt
- training-datasets/math/test.txt
"""

import sys
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    print("Error: datasets library not installed")
    print("Install with: pip install datasets")
    sys.exit(1)

# Paths
DATASETS_DIR = Path("training-datasets/math")
TRAIN_FILE = DATASETS_DIR / "train.txt"
TEST_FILE = DATASETS_DIR / "test.txt"


def format_problem(example):
    """Format a math problem with solution"""
    lines = []
    lines.append(f"Problem ({example['type']}, Level {example['level']}):")
    lines.append(example['problem'])
    lines.append("")
    lines.append("Solution:")
    lines.append(example['solution'])
    lines.append("")
    return '\n'.join(lines)


def main():
    print("=" * 80)
    print("MATH Competition Dataset Preparation")
    print("=" * 80)
    print("\nDownloading from HuggingFace: hendrycks/competition_math")
    print("This may take a few minutes...")

    # Load dataset
    try:
        dataset = load_dataset("hendrycks/competition_math")
        print(f"  ✓ Downloaded successfully")
    except Exception as e:
        print(f"  ✗ Error downloading: {e}")
        sys.exit(1)

    # Create output directory
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    # Process splits
    splits = [
        ('train', TRAIN_FILE),
        ('test', TEST_FILE),
    ]

    stats = {}
    for split_name, output_file in splits:
        print(f"\nProcessing {split_name} split...")

        problems = []
        type_counts = {}

        for example in dataset[split_name]:
            problems.append(format_problem(example))
            prob_type = example['type']
            type_counts[prob_type] = type_counts.get(prob_type, 0) + 1

        content = ('\n' + '=' * 80 + '\n\n').join(problems)

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(content)

        size_mb = output_file.stat().st_size / (1024 * 1024)
        stats[split_name] = {
            'count': len(problems),
            'size_mb': size_mb,
            'types': type_counts
        }
        print(f"  ✓ Wrote {len(problems):,} problems to {output_file}")

    # Statistics
    print("\n" + "=" * 80)
    print("Dataset Summary")
    print("=" * 80)

    for split_name, info in stats.items():
        print(f"\n{split_name.capitalize()}:")
        print(f"  Problems: {info['count']:,}")
        print(f"  Size: {info['size_mb']:.1f} MB")
        print(f"  Categories:")
        for prob_type, count in sorted(info['types'].items()):
            print(f"    - {prob_type}: {count}")

    # Sample
    print("\n" + "=" * 80)
    print("Sample Problem")
    print("=" * 80)
    sample = format_problem(dataset['train'][0])
    print(sample[:1000] if len(sample) > 1000 else sample)

    print("\n" + "=" * 80)
    print("Preparation Complete!")
    print("=" * 80)


if __name__ == '__main__':
    main()
