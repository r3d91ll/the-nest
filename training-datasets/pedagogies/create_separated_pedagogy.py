#!/usr/bin/env python3
"""
Create Separated Pedagogy - Foundation as Standalone File

GOAL: Foundation (L0-L2) presented in EVERY iteration
  - foundation.txt: Single file with ALL syllables + words (used every iteration)
  - level3_texts.jsonl: Just the reading texts (no foundation embedded)
  - level4_texts.jsonl: Just the reading texts (no foundation embedded)
  - level5_texts.jsonl: Just the reading texts (no foundation embedded)

TRAINING: get_batch() will concatenate: foundation + text_chunk
Result: Foundation strengthens with CONSTANT repetition
"""

import json
from pathlib import Path

# Paths
PEDAGOGY_DIR = Path(__file__).parent
L1_PATH = PEDAGOGY_DIR / "level1_kitchen_sink/data/syllables_exhaustive.jsonl"
L2_PATH = PEDAGOGY_DIR / "level2_flash_cards/data/flash_cards_math_vocab.jsonl"
L3_PATH = PEDAGOGY_DIR / "L3-L5_easypeasy/level3/data/combined.jsonl"
L4_PATH = PEDAGOGY_DIR / "L3-L5_easypeasy/level4/data/combined.jsonl"
L5_PATH = PEDAGOGY_DIR / "L3-L5_easypeasy/level5/data/combined.jsonl"

OUTPUT_DIR = PEDAGOGY_DIR / "separated"
OUTPUT_DIR.mkdir(exist_ok=True)

def load_jsonl(path: Path) -> list:
    """Load JSONL file and extract 'text' fields."""
    texts = []
    with open(path, 'r') as f:
        for line in f:
            entry = json.loads(line)
            text = entry.get('text', '')
            if text:
                texts.append(text)
    return texts

def create_foundation_file():
    """
    Create standalone foundation.txt file.
    This file will be loaded ONCE and prepended to EVERY iteration.
    """
    print("Creating standalone foundation file...")

    # Load Level 1: All syllables
    print(f"  Loading Level 1: {L1_PATH}")
    l1_syllables = load_jsonl(L1_PATH)
    print(f"    ✓ Loaded {len(l1_syllables)} syllables")

    # Load Level 2: Words/math
    print(f"  Loading Level 2: {L2_PATH}")
    l2_words = load_jsonl(L2_PATH)
    print(f"    ✓ Loaded {len(l2_words)} word/math blocks")

    # Build foundation content
    foundation_parts = []

    # Part 1: All syllables (space-separated for compactness)
    foundation_parts.append("=== FOUNDATION: SYLLABLES ===\n")
    foundation_parts.append(" ".join(l1_syllables))
    foundation_parts.append("\n\n")

    # Part 2: All word/math blocks
    foundation_parts.append("=== FOUNDATION: WORDS & SYMBOLS ===\n")
    for block in l2_words:
        foundation_parts.append(block)
        foundation_parts.append("\n")

    foundation_parts.append("\n=== APPLICATION: TEXT ===\n")

    foundation_text = "".join(foundation_parts)

    # Write to file
    foundation_path = OUTPUT_DIR / "foundation.txt"
    with open(foundation_path, 'w') as f:
        f.write(foundation_text)

    print(f"  ✓ Foundation file created: {foundation_path}")
    print(f"    Size: {len(foundation_text):,} characters")
    return foundation_text

def extract_texts_only(input_path: Path, output_path: Path, level_name: str):
    """
    Extract just the reading texts (without foundation).
    """
    print(f"\nExtracting texts: {level_name}...")
    print(f"  Input: {input_path}")
    print(f"  Output: {output_path}")

    texts = load_jsonl(input_path)
    # Filter out empty entries
    texts = [t for t in texts if t.strip()]

    print(f"  ✓ Loaded {len(texts)} texts")

    # Write as JSONL (just the texts, no foundation)
    with open(output_path, 'w') as f:
        for text in texts:
            entry = {"text": text}
            f.write(json.dumps(entry) + '\n')

    print(f"  ✓ Wrote {len(texts)} text entries")

    avg_size = sum(len(t) for t in texts) / len(texts) if texts else 0
    print(f"    Average text size: {avg_size:,.0f} characters")

def main():
    print("=" * 70)
    print("CREATE SEPARATED PEDAGOGY")
    print("=" * 70)
    print()
    print("Goal: Foundation presented in EVERY iteration")
    print("  - foundation.txt: Loaded once, used every iteration")
    print("  - levelN_texts.jsonl: Just reading texts (no foundation)")
    print()

    # Create standalone foundation file
    foundation_text = create_foundation_file()

    # Extract texts only (from original files, NOT compositional)
    extract_texts_only(
        L3_PATH,
        OUTPUT_DIR / "level3_texts.jsonl",
        "Level 3 (High School Reading)"
    )

    extract_texts_only(
        L4_PATH,
        OUTPUT_DIR / "level4_texts.jsonl",
        "Level 4 (Undergraduate Reading)"
    )

    extract_texts_only(
        L5_PATH,
        OUTPUT_DIR / "level5_texts.jsonl",
        "Level 5 (Advanced Reading)"
    )

    print()
    print("=" * 70)
    print("✓ SEPARATED PEDAGOGY CREATED")
    print("=" * 70)
    print()
    print(f"Output directory: {OUTPUT_DIR}")
    print()
    print("Files created:")
    print("  1. foundation.txt - Used in EVERY iteration")
    print("  2. level3_texts.jsonl - 12 reading texts")
    print("  3. level4_texts.jsonl - 12 reading texts")
    print("  4. level5_texts.jsonl - 24 reading texts")
    print()
    print("Next steps:")
    print("  1. Update train.py to load foundation.txt ONCE")
    print("  2. Modify get_batch() to concatenate: foundation + text")
    print("  3. Foundation tokens will be IDENTICAL every iteration")
    print()
    print("Result: Constant repetition strengthens foundation connections")

if __name__ == "__main__":
    main()
