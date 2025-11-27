#!/usr/bin/env python3
"""
Prepare Shakespeare Dataset for BDH Training

Tiny Shakespeare:
- Complete works of Shakespeare (~1.1MB)
- Classic character-level language modeling dataset
- Used by Karpathy's char-rnn and many tutorials

This is the simplest dataset - just a single text file download.

Output:
- training-datasets/shakespeare/input.txt
"""

import requests
from pathlib import Path

# Paths
DATASETS_DIR = Path("training-datasets/shakespeare")
OUTPUT_FILE = DATASETS_DIR / "input.txt"

# Source URL (Karpathy's char-rnn dataset)
SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"


def download_shakespeare():
    """Download Tiny Shakespeare dataset"""

    print("=" * 80)
    print("Shakespeare Dataset Preparation")
    print("=" * 80)

    print(f"\nDownloading from: {SHAKESPEARE_URL}")

    try:
        response = requests.get(SHAKESPEARE_URL, timeout=30)
        response.raise_for_status()
        text = response.text

        print(f"  ✓ Downloaded {len(text):,} characters")

    except requests.RequestException as e:
        print(f"  ✗ Error downloading: {e}")
        return None

    return text


def main():
    # Download
    text = download_shakespeare()

    if text is None:
        print("\n✗ Failed to download Shakespeare dataset")
        return

    # Create directory and save
    DATASETS_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, 'w', encoding='utf-8') as f:
        f.write(text)

    # Statistics
    num_chars = len(text)
    num_bytes = len(text.encode('utf-8'))
    num_lines = text.count('\n')
    unique_chars = len(set(text))

    print("\n" + "=" * 80)
    print("Dataset Summary")
    print("=" * 80)
    print(f"\nFile: {OUTPUT_FILE}")
    print(f"Size: {num_bytes:,} bytes ({num_bytes / 1024:.1f} KB)")
    print(f"Characters: {num_chars:,}")
    print(f"Lines: {num_lines:,}")
    print(f"Unique characters: {unique_chars}")

    # Show sample
    print("\n" + "=" * 80)
    print("Sample (first 500 chars)")
    print("=" * 80)
    print(text[:500])

    print("\n" + "=" * 80)
    print("Preparation Complete!")
    print("=" * 80)
    print("\nThis dataset is ready for the reference experiments:")
    print("  python experiments/bdh_classic_10m/code/train.py")
    print("  python experiments/bdh_tokenized_10m/code/train.py")


if __name__ == '__main__':
    main()
