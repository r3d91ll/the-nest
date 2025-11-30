"""
Prepare CodeParrot Python Dataset for BDH Training

CodeParrot:
- Clean Python code from GitHub
- ~5GB of Python source code
- Good for code understanding and generation
- From: codeparrot/codeparrot-clean on HuggingFace

Output:
- training-datasets/codeparrot/train.txt
"""

import sys
import argparse
from pathlib import Path

try:
    from datasets import load_dataset
except ImportError:
    print("Error: datasets library not installed")
    print("Install with: pip install datasets")
    sys.exit(1)

# Paths
DATASETS_DIR = Path("training-datasets/codeparrot")
TRAIN_FILE = DATASETS_DIR / "train.txt"


def main():
    parser = argparse.ArgumentParser(description="Prepare CodeParrot dataset")
    parser.add_argument('--subset', type=int, default=100000,
                        help='Number of files to download (default: 100000)')
    args = parser.parse_args()

    print("=" * 80)
    print("CodeParrot Python Dataset Preparation")
    print("=" * 80)
    print("\nDownloading from HuggingFace: codeparrot/codeparrot-clean")
    print(f"Downloading {args.subset:,} Python files...")
    print("This may take a while...")

    # Create output directory
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    # Load dataset with streaming
    try:
        dataset = load_dataset("codeparrot/codeparrot-clean", split='train', streaming=True)
        print(f"  ✓ Connected to dataset")
    except Exception as e:
        print(f"  ✗ Error connecting: {e}")
        sys.exit(1)

    # Process files
    print("\nProcessing Python files...")

    with open(TRAIN_FILE, 'w', encoding='utf-8') as f:
        count = 0
        for example in dataset:
            # Write code with file separator
            f.write("# " + "=" * 70 + "\n")
            f.write(f"# File: {count}\n")
            f.write("# " + "=" * 70 + "\n")
            f.write(example['content'])
            f.write('\n\n')
            count += 1

            if count % 10000 == 0:
                print(f"  Processed {count:,} files...")

            if count >= args.subset:
                print(f"  Reached limit of {args.subset:,} files")
                break

    # Statistics
    size_mb = TRAIN_FILE.stat().st_size / (1024 * 1024)

    print("\n" + "=" * 80)
    print("Dataset Summary")
    print("=" * 80)
    print(f"\nFile: {TRAIN_FILE}")
    print(f"Python files: {count:,}")
    print(f"Size: {size_mb:.1f} MB ({size_mb / 1024:.2f} GB)")

    # Sample
    print("\n" + "=" * 80)
    print("Sample (first 500 chars)")
    print("=" * 80)
    with open(TRAIN_FILE, 'r', encoding='utf-8') as f:
        print(f.read(500))

    print("\n" + "=" * 80)
    print("Preparation Complete!")
    print("=" * 80)


if __name__ == '__main__':
    main()
