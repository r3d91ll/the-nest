#!/usr/bin/env python3
"""
Generate Kitchen Sink Level 1 Pedagogy

Creates exhaustive enumeration of all 2-letter and 3-letter syllable combinations
plus numbers 10-100 for Level 1 training.

Total output: 18,343 iterations
- 2-letter: 676 (aa-zz)
- 3-letter: 17,576 (aaa-zzz)
- Numbers: 91 (10-100)

Output format: JSONL with each line containing a syllable or number
"""

import json
from pathlib import Path
from typing import List
import string

# Constants
LOWERCASE = string.ascii_lowercase  # 'abcdefghijklmnopqrstuvwxyz'
OUTPUT_DIR = Path(__file__).parent / 'data'
OUTPUT_FILE = OUTPUT_DIR / 'syllables_exhaustive.jsonl'


def generate_2_letter_combinations() -> List[str]:
    """
    Generate all 2-letter combinations (aa-zz).

    Returns:
        List of 676 2-letter combinations
    """
    combinations = []
    for c1 in LOWERCASE:
        for c2 in LOWERCASE:
            combinations.append(f"{c1}{c2}")

    return combinations


def generate_3_letter_combinations() -> List[str]:
    """
    Generate all 3-letter combinations (aaa-zzz).

    Returns:
        List of 17,576 3-letter combinations
    """
    combinations = []
    for c1 in LOWERCASE:
        for c2 in LOWERCASE:
            for c3 in LOWERCASE:
                combinations.append(f"{c1}{c2}{c3}")

    return combinations


def generate_numbers_10_to_100() -> List[str]:
    """
    Generate numbers from 10 to 100 inclusive.

    Returns:
        List of 91 number strings
    """
    return [str(n) for n in range(10, 101)]


def write_jsonl(syllables: List[str], output_file: Path):
    """
    Write syllables to JSONL file.

    Each line is a JSON object with 'text' field containing the syllable.

    Args:
        syllables: List of syllable strings
        output_file: Path to output JSONL file
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        for syllable in syllables:
            entry = {'text': syllable}
            f.write(json.dumps(entry) + '\n')


def main():
    """Generate all syllable combinations and write to JSONL."""
    print("=" * 70)
    print("Kitchen Sink Level 1 Pedagogy Generator")
    print("=" * 70)
    print()

    # Generate all combinations
    print("Generating 2-letter combinations (aa-zz)...")
    two_letter = generate_2_letter_combinations()
    print(f"  ✓ Generated {len(two_letter):,} combinations")
    print(f"    First 5: {two_letter[:5]}")
    print(f"    Last 5:  {two_letter[-5:]}")
    print()

    print("Generating 3-letter combinations (aaa-zzz)...")
    three_letter = generate_3_letter_combinations()
    print(f"  ✓ Generated {len(three_letter):,} combinations")
    print(f"    First 5: {three_letter[:5]}")
    print(f"    Last 5:  {three_letter[-5:]}")
    print()

    print("Generating numbers (10-100)...")
    numbers = generate_numbers_10_to_100()
    print(f"  ✓ Generated {len(numbers):,} numbers")
    print(f"    First 5: {numbers[:5]}")
    print(f"    Last 5:  {numbers[-5:]}")
    print()

    # Combine all syllables
    all_syllables = two_letter + three_letter + numbers
    total = len(all_syllables)

    print(f"Total syllables: {total:,}")
    print(f"  - 2-letter: {len(two_letter):,}")
    print(f"  - 3-letter: {len(three_letter):,}")
    print(f"  - Numbers:  {len(numbers):,}")
    print()

    # Write to JSONL
    print(f"Writing to: {OUTPUT_FILE}")
    write_jsonl(all_syllables, OUTPUT_FILE)

    # Verify file size
    file_size_kb = OUTPUT_FILE.stat().st_size / 1024
    print(f"  ✓ Wrote {total:,} entries ({file_size_kb:.1f} KB)")
    print()

    # Sample verification
    print("Sample entries (first 10 lines):")
    with open(OUTPUT_FILE, 'r') as f:
        for i, line in enumerate(f):
            if i >= 10:
                break
            entry = json.loads(line)
            print(f"  {i+1:2d}. {entry}")

    print()
    print("=" * 70)
    print("✓ Kitchen Sink Level 1 Pedagogy Generated Successfully!")
    print("=" * 70)
    print()
    print("Summary:")
    print(f"  Output file: {OUTPUT_FILE}")
    print(f"  Total iterations: {total:,}")
    print(f"  File size: {file_size_kb:.1f} KB")
    print()
    print("This pedagogy provides exhaustive syllable coverage for Level 1.")
    print("Level 2+ training will reinforce only syllables used in real words.")


if __name__ == "__main__":
    main()
