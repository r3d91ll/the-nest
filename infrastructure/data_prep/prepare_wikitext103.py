"""
Prepare WikiText-103 Dataset for BDH Training

WikiText-103:
- High-quality Wikipedia articles
- ~500MB of clean, well-formatted text
- Standard benchmark for language modeling
- From: wikitext on HuggingFace

Output:
- training-datasets/wikitext-103/train.txt
- training-datasets/wikitext-103/validation.txt
- training-datasets/wikitext-103/test.txt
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
DATASETS_DIR = Path("training-datasets/wikitext-103")
TRAIN_FILE = DATASETS_DIR / "train.txt"
VAL_FILE = DATASETS_DIR / "validation.txt"
TEST_FILE = DATASETS_DIR / "test.txt"


def main():
    print("=" * 80)
    print("WikiText-103 Dataset Preparation")
    print("=" * 80)
    print("\nDownloading from HuggingFace: wikitext (wikitext-103-raw-v1)")
    print("This may take a few minutes...")

    # Load dataset
    try:
        dataset = load_dataset("wikitext", "wikitext-103-raw-v1")
        print(f"  ✓ Downloaded successfully")
    except Exception as e:
        print(f"  ✗ Error downloading: {e}")
        sys.exit(1)

    # Create output directory
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    # Process each split
    splits = [
        ('train', TRAIN_FILE),
        ('validation', VAL_FILE),
        ('test', TEST_FILE),
    ]

    stats = {}
    for split_name, output_file in splits:
        print(f"\nProcessing {split_name} split...")
        texts = [example['text'] for example in dataset[split_name]]

        # Join with newlines (already formatted as paragraphs)
        content = '\n'.join(texts)

        with open(output_file, 'w', encoding='utf-8') as f:
            f.write(content)

        size_mb = output_file.stat().st_size / (1024 * 1024)
        stats[split_name] = {'lines': len(texts), 'size_mb': size_mb}
        print(f"  ✓ Wrote {len(texts):,} lines to {output_file} ({size_mb:.1f} MB)")

    # Statistics
    print("\n" + "=" * 80)
    print("Dataset Summary")
    print("=" * 80)
    total_size = 0
    for split_name, info in stats.items():
        print(f"\n{split_name.capitalize()}:")
        print(f"  Lines: {info['lines']:,}")
        print(f"  Size: {info['size_mb']:.1f} MB")
        total_size += info['size_mb']
    print(f"\nTotal: {total_size:.1f} MB")

    # Sample
    print("\n" + "=" * 80)
    print("Sample (first 500 chars of train)")
    print("=" * 80)
    with open(TRAIN_FILE, 'r', encoding='utf-8') as f:
        print(f.read(500))

    print("\n" + "=" * 80)
    print("Preparation Complete!")
    print("=" * 80)


if __name__ == '__main__':
    main()
