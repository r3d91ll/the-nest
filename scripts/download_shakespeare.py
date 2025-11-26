#!/usr/bin/env python3
"""
Download Shakespeare dataset for BDH reference experiments.

This script downloads the Tiny Shakespeare dataset (~1MB) used by the
bdh_classic_10m and bdh_tokenized_10m reference experiments.

Usage:
    python scripts/download_shakespeare.py
"""

import urllib.request
import sys
from pathlib import Path

# Shakespeare dataset URL (from Karpathy's char-rnn)
SHAKESPEARE_URL = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"

def main():
    # Determine project root (parent of scripts/)
    script_dir = Path(__file__).parent
    project_root = script_dir.parent

    # Create output directory
    output_dir = project_root / "training-datasets" / "shakespeare"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "input.txt"

    # Check if already exists
    if output_file.exists():
        size_kb = output_file.stat().st_size / 1024
        print(f"Dataset already exists: {output_file}")
        print(f"Size: {size_kb:.1f} KB")

        response = input("Re-download? [y/N]: ").strip().lower()
        if response != 'y':
            print("Skipping download.")
            return

    # Download
    print(f"Downloading Tiny Shakespeare dataset...")
    print(f"URL: {SHAKESPEARE_URL}")
    print(f"Destination: {output_file}")

    try:
        urllib.request.urlretrieve(SHAKESPEARE_URL, output_file)
    except Exception as e:
        print(f"Error downloading: {e}")
        sys.exit(1)

    # Verify
    if output_file.exists():
        size_kb = output_file.stat().st_size / 1024
        with open(output_file, 'r', encoding='utf-8') as f:
            text = f.read()

        print(f"\nDownload complete!")
        print(f"  File: {output_file}")
        print(f"  Size: {size_kb:.1f} KB ({len(text):,} characters)")
        print(f"  Preview: {text[:100]}...")
        print(f"\nYou can now run the reference experiments:")
        print(f"  python experiments/bdh_classic_10m/code/train.py")
        print(f"  python experiments/bdh_tokenized_10m/code/train.py")
    else:
        print("Error: Download failed - file not created")
        sys.exit(1)


if __name__ == "__main__":
    main()
