"""
Prepare The Stack Dataset for BDH Training (English subset)

The Stack:
- Massive multilingual code dataset from BigCode
- We download only Python (most common, well-documented)
- Requires HuggingFace authentication for access
- From: bigcode/the-stack on HuggingFace

Note: Requires accepting terms at https://huggingface.co/datasets/bigcode/the-stack
and running `huggingface-cli login` first.

Output:
- training-datasets/the-stack/python.txt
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
DATASETS_DIR = Path("training-datasets/the-stack")
TRAIN_FILE = DATASETS_DIR / "python.txt"


def main():
    parser = argparse.ArgumentParser(description="Prepare The Stack dataset")
    parser.add_argument('--subset', type=int, default=50000,
                        help='Number of files to download (default: 50000)')
    parser.add_argument('--lang', type=str, default='python',
                        help='Programming language (default: python)')
    args = parser.parse_args()

    print("=" * 80)
    print("The Stack Dataset Preparation")
    print("=" * 80)
    print("\nDownloading from HuggingFace: bigcode/the-stack")
    print(f"Language: {args.lang}")
    print(f"Downloading {args.subset:,} files...")
    print("\nNOTE: This dataset requires HuggingFace authentication.")
    print("If this fails, run: huggingface-cli login")
    print("And accept terms at: https://huggingface.co/datasets/bigcode/the-stack")
    print()

    # Create output directory
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    # Load dataset with streaming
    try:
        dataset = load_dataset(
            "bigcode/the-stack",
            data_dir=f"data/{args.lang}",
            split='train',
            streaming=True
        )
        print(f"  ✓ Connected to dataset")
    except Exception as e:
        print(f"  ✗ Error connecting: {e}")
        print("\nMake sure you have:")
        print("  1. Accepted terms at https://huggingface.co/datasets/bigcode/the-stack")
        print("  2. Logged in with: huggingface-cli login")
        sys.exit(1)

    # Process files
    print("\nProcessing files...")

    output_file = DATASETS_DIR / f"{args.lang}.txt"

    with open(output_file, 'w', encoding='utf-8') as f:
        count = 0
        for example in dataset:
            # Write code with metadata
            f.write("# " + "=" * 70 + "\n")
            f.write(f"# Repository: {example.get('repository_name', 'unknown')}\n")
            f.write(f"# Path: {example.get('path', 'unknown')}\n")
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
    size_mb = output_file.stat().st_size / (1024 * 1024)

    print("\n" + "=" * 80)
    print("Dataset Summary")
    print("=" * 80)
    print(f"\nFile: {output_file}")
    print(f"Language: {args.lang}")
    print(f"Files: {count:,}")
    print(f"Size: {size_mb:.1f} MB ({size_mb / 1024:.2f} GB)")

    # Sample
    print("\n" + "=" * 80)
    print("Sample (first 500 chars)")
    print("=" * 80)
    with open(output_file, 'r', encoding='utf-8') as f:
        print(f.read(500))

    print("\n" + "=" * 80)
    print("Preparation Complete!")
    print("=" * 80)


if __name__ == '__main__':
    main()
