"""
Prepare HellaSwag Dataset for BDH Training

HellaSwag:
- Commonsense reasoning dataset
- Sentence completion with plausible but wrong options
- Tests understanding of everyday situations
- ~40K training examples
- From: Rowan/hellaswag on HuggingFace

Output:
- training-datasets/hellaswag/train.txt
- training-datasets/hellaswag/validation.txt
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
DATASETS_DIR = Path("training-datasets/hellaswag")
TRAIN_FILE = DATASETS_DIR / "train.txt"
VAL_FILE = DATASETS_DIR / "validation.txt"


def format_example(example):
    """Format a HellaSwag example"""
    lines = []
    lines.append(f"Activity: {example['activity_label']}")
    lines.append(f"Context: {example['ctx']}")
    lines.append("")
    lines.append("Options:")
    label = int(example['label'])
    for i, ending in enumerate(example['endings']):
        marker = "✓" if i == label else " "
        lines.append(f"  {marker} {chr(65+i)}. {ending}")
    lines.append("")
    lines.append(f"Correct: {chr(65 + label)}")
    lines.append("")
    return '\n'.join(lines)


def main():
    print("=" * 80)
    print("HellaSwag Dataset Preparation")
    print("=" * 80)
    print("\nDownloading from HuggingFace: Rowan/hellaswag")
    print("This may take a few minutes...")

    # Load dataset
    try:
        dataset = load_dataset("Rowan/hellaswag")
        print(f"  ✓ Downloaded successfully")
    except Exception as e:
        print(f"  ✗ Error downloading: {e}")
        sys.exit(1)

    # Create output directory
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    # Process splits
    splits = [
        ('train', TRAIN_FILE),
        ('validation', VAL_FILE),
    ]

    stats = {}
    for split_name, output_file in splits:
        print(f"\nProcessing {split_name} split...")

        examples = []
        for ex in dataset[split_name]:
            examples.append(format_example(ex))

        content = ('\n' + '=' * 60 + '\n\n').join(examples)

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(content)

        size_mb = output_file.stat().st_size / (1024 * 1024)
        stats[split_name] = {'count': len(examples), 'size_mb': size_mb}
        print(f"  ✓ Wrote {len(examples):,} examples to {output_file}")

    # Statistics
    print("\n" + "=" * 80)
    print("Dataset Summary")
    print("=" * 80)
    total_size = 0
    for split_name, info in stats.items():
        print(f"\n{split_name.capitalize()}:")
        print(f"  Examples: {info['count']:,}")
        print(f"  Size: {info['size_mb']:.1f} MB")
        total_size += info['size_mb']
    print(f"\nTotal: {total_size:.1f} MB")

    # Sample
    print("\n" + "=" * 80)
    print("Sample Example")
    print("=" * 80)
    print(format_example(dataset['train'][0]))

    print("\n" + "=" * 80)
    print("Preparation Complete!")
    print("=" * 80)


if __name__ == '__main__':
    main()
