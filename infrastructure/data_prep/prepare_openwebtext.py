"""
Prepare OpenWebText Dataset for BDH Training

OpenWebText:
- Open-source recreation of WebText (GPT-2 training data)
- Web pages extracted from Reddit submissions
- Very large dataset (~38GB full, we download a subset)
- From: openwebtext on HuggingFace

Note: This downloads the full dataset which is large.
Consider using --subset flag for smaller experiments.

Output:
- training-datasets/openwebtext/train.txt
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
DATASETS_DIR = Path("training-datasets/openwebtext")
TRAIN_FILE = DATASETS_DIR / "train.txt"


def main():
    parser = argparse.ArgumentParser(description="Prepare OpenWebText dataset")
    parser.add_argument('--subset', type=int, default=None,
                        help='Number of documents to download (default: all)')
    parser.add_argument('--streaming', action='store_true',
                        help='Use streaming mode for large dataset')
    args = parser.parse_args()

    print("=" * 80)
    print("OpenWebText Dataset Preparation")
    print("=" * 80)
    print("\nDownloading from HuggingFace: openwebtext")

    if args.subset:
        print(f"Subset mode: downloading {args.subset:,} documents")
    else:
        print("WARNING: Full dataset is ~38GB. Use --subset N for smaller download.")

    print("This may take a while...")

    # Create output directory
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    # Load dataset
    try:
        if args.streaming:
            dataset = load_dataset("openwebtext", split='train', streaming=True)
            print(f"  ✓ Connected to dataset (streaming mode)")
        else:
            dataset = load_dataset("openwebtext", split='train')
            print(f"  ✓ Downloaded successfully")
    except Exception as e:
        print(f"  ✗ Error downloading: {e}")
        sys.exit(1)

    # Process documents
    print("\nProcessing documents...")

    with open(TRAIN_FILE, 'w', encoding='utf-8') as f:
        count = 0
        for example in dataset:
            f.write(example['text'])
            f.write('\n\n')  # Document separator
            count += 1

            if count % 100000 == 0:
                print(f"  Processed {count:,} documents...")

            if args.subset and count >= args.subset:
                print(f"  Reached subset limit of {args.subset:,} documents")
                break

    # Statistics
    size_mb = TRAIN_FILE.stat().st_size / (1024 * 1024)

    print("\n" + "=" * 80)
    print("Dataset Summary")
    print("=" * 80)
    print(f"\nFile: {TRAIN_FILE}")
    print(f"Documents: {count:,}")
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
