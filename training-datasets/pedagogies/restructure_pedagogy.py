#!/usr/bin/env python3
"""
Restructure Pedagogy Files - Compositional Presentation

PROBLEM: Current pedagogy presents levels SEQUENTIALLY:
  - Iterations 0-18,342: Only syllables (Level 1)
  - Iterations 18,343-18,542: Only words/math (Level 2)
  - Iterations 18,543+: Only reading texts (Level 3-5)

This causes dramatic loss spikes when transitioning to new material.

SOLUTION: COMPOSITIONAL presentation where EVERY iteration includes:
  - Foundation prefix: ALL Level 1 syllables + ALL Level 2 words/math
  - Application: Complete text from Level 3, 4, or 5

Result: Model sees primitives → composition in EVERY iteration.
"""

import json
from pathlib import Path
from typing import List, Dict

# Paths
PEDAGOGY_DIR = Path(__file__).parent
L1_PATH = PEDAGOGY_DIR / "level1_kitchen_sink/data/syllables_exhaustive.jsonl"
L2_PATH = PEDAGOGY_DIR / "level2_flash_cards/data/flash_cards_math_vocab.jsonl"
L3_PATH = PEDAGOGY_DIR / "L3-L5_easypeasy/level3/data/combined.jsonl"
L4_PATH = PEDAGOGY_DIR / "L3-L5_easypeasy/level4/data/combined.jsonl"
L5_PATH = PEDAGOGY_DIR / "L3-L5_easypeasy/level5/data/combined.jsonl"

OUTPUT_DIR = PEDAGOGY_DIR / "compositional"
OUTPUT_DIR.mkdir(exist_ok=True)

def load_jsonl(path: Path) -> List[str]:
    """Load JSONL file and extract 'text' fields."""
    texts = []
    with open(path, 'r') as f:
        for line in f:
            entry = json.loads(line)
            text = entry.get('text', '')
            if text:  # Skip empty entries
                texts.append(text)
    return texts

def build_foundation_prefix() -> str:
    """
    Build foundation prefix from Level 1 (syllables) + Level 2 (words/math).

    This prefix will be prepended to EVERY Level 3-5 text entry.
    """
    print("Building foundation prefix...")

    # Load Level 1: All syllables
    print(f"  Loading Level 1: {L1_PATH}")
    l1_syllables = load_jsonl(L1_PATH)
    print(f"    ✓ Loaded {len(l1_syllables)} syllables")

    # Load Level 2: Words/math
    print(f"  Loading Level 2: {L2_PATH}")
    l2_words = load_jsonl(L2_PATH)
    print(f"    ✓ Loaded {len(l2_words)} word/math blocks")

    # Combine into foundation prefix
    # Format: syllables separated by spaces, then word blocks
    foundation_parts = []

    # Part 1: All syllables (compact, space-separated)
    foundation_parts.append("=== FOUNDATION: SYLLABLES ===\n")
    foundation_parts.append(" ".join(l1_syllables))
    foundation_parts.append("\n\n")

    # Part 2: All word/math blocks
    foundation_parts.append("=== FOUNDATION: WORDS & SYMBOLS ===\n")
    for block in l2_words:
        foundation_parts.append(block)
        foundation_parts.append("\n")

    foundation_parts.append("\n=== APPLICATION: TEXT ===\n")

    foundation_prefix = "".join(foundation_parts)

    print(f"  ✓ Foundation prefix built: {len(foundation_prefix):,} characters")
    return foundation_prefix

def restructure_level(
    input_path: Path,
    output_path: Path,
    level_name: str,
    foundation_prefix: str
):
    """
    Restructure a single level: prepend foundation to each text entry.
    """
    print(f"\nRestructuring {level_name}...")
    print(f"  Input: {input_path}")
    print(f"  Output: {output_path}")

    # Load existing texts
    texts = load_jsonl(input_path)
    print(f"  ✓ Loaded {len(texts)} texts")

    # Create new entries with foundation prefix
    restructured_count = 0
    with open(output_path, 'w') as f:
        for text in texts:
            # Skip empty entries
            if not text.strip():
                continue

            # Prepend foundation to this text
            compositional_text = foundation_prefix + text

            # Write as JSONL entry
            entry = {"text": compositional_text}
            f.write(json.dumps(entry) + '\n')
            restructured_count += 1

    print(f"  ✓ Wrote {restructured_count} compositional entries")

    # Calculate statistics
    avg_foundation_size = len(foundation_prefix)
    avg_text_size = sum(len(t) for t in texts) / len(texts) if texts else 0
    avg_total_size = avg_foundation_size + avg_text_size

    print(f"  Statistics:")
    print(f"    Foundation size: {avg_foundation_size:,} chars")
    print(f"    Average text size: {avg_text_size:,.0f} chars")
    print(f"    Average total size: {avg_total_size:,.0f} chars")

def main():
    print("=" * 70)
    print("PEDAGOGY RESTRUCTURING - COMPOSITIONAL PRESENTATION")
    print("=" * 70)
    print()
    print("Goal: Prepend Level 1 + Level 2 foundation to every Level 3-5 text")
    print("Result: Model sees primitives → composition in EVERY iteration")
    print()

    # Build foundation prefix (Level 1 + Level 2)
    foundation_prefix = build_foundation_prefix()

    # Restructure each level
    restructure_level(
        L3_PATH,
        OUTPUT_DIR / "level3_compositional.jsonl",
        "Level 3 (High School Reading)",
        foundation_prefix
    )

    restructure_level(
        L4_PATH,
        OUTPUT_DIR / "level4_compositional.jsonl",
        "Level 4 (Undergraduate Reading)",
        foundation_prefix
    )

    restructure_level(
        L5_PATH,
        OUTPUT_DIR / "level5_compositional.jsonl",
        "Level 5 (Advanced Reading)",
        foundation_prefix
    )

    print()
    print("=" * 70)
    print("✓ RESTRUCTURING COMPLETE")
    print("=" * 70)
    print()
    print(f"Output directory: {OUTPUT_DIR}")
    print()
    print("Next steps:")
    print("1. Review generated files in compositional/ directory")
    print("2. Update train.py CURRICULUM paths to point to compositional/*.jsonl")
    print("3. Restart training with --clean-start")
    print()
    print("Expected result:")
    print("  - NO more loss spikes at level transitions")
    print("  - Smooth loss curve throughout training")
    print("  - Model sees foundation pedagogy in every iteration")

if __name__ == "__main__":
    main()
