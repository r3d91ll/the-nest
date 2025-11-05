#!/usr/bin/env python3
"""
Generate Flash Cards Level 2 Pedagogy

Creates syllable-to-word composition training data showing how syllables
combine to form complete words.

Format: "how ev er however" (syllables + whole word)
Each iteration: 250 randomly selected words

Output: flash_cards_vocab.jsonl
"""

import json
import random
from pathlib import Path
from typing import List, Tuple

# Paths
VOCAB_FILE = Path(__file__).parent.parent.parent / 'vocabulary_50k.jsonl'
OUTPUT_DIR = Path(__file__).parent / 'data'
OUTPUT_FILE = OUTPUT_DIR / 'flash_cards_vocab.jsonl'

# Configuration
WORDS_PER_ITERATION = 250
NUM_ITERATIONS = 200  # 50,000 words / 250 per iteration = 200 for full coverage
RANDOM_SEED = 42


def syllabify_word(word: str) -> str:
    """
    Simple syllabification using basic English rules.

    Rules:
    1. Vowels form syllable nuclei
    2. Split between double consonants: hap-py
    3. Split before consonant + vowel: o-pen
    4. Keep consonant clusters with following vowel: ta-ble
    5. Handle -le endings: sim-ple

    Args:
        word: Word to syllabify

    Returns:
        Space-separated syllables
    """
    word = word.lower()
    vowels = set('aeiouy')

    # Words 3 characters or less - don't split
    if len(word) <= 3:
        return word

    syllables = []
    current = []

    i = 0
    while i < len(word):
        char = word[i]
        current.append(char)

        # Look ahead for syllable breaks
        if i < len(word) - 2:
            curr_char = word[i]
            next_char = word[i + 1]
            next_next_char = word[i + 2]

            # Rule: -le ending (table, simple, apple)
            if i >= 1 and next_char == 'l' and next_next_char == 'e':
                if i < len(word) - 2:
                    # Add current syllable and start -le syllable
                    syllables.append(''.join(current[:-1]))
                    current = [curr_char]
                i += 1
                continue

            # Rule: Split between double consonants (hap-py, let-ter)
            if (curr_char == next_char and
                curr_char not in vowels and
                i > 0 and word[i-1] in vowels):
                syllables.append(''.join(current[:-1]))
                current = [curr_char]
                i += 1
                continue

            # Rule: Split before consonant + vowel (o-pen, ba-by)
            if (curr_char in vowels and
                next_char not in vowels and
                next_next_char in vowels):
                syllables.append(''.join(current))
                current = []
                i += 1
                continue

        i += 1

    # Add remaining characters
    if current:
        syllables.append(''.join(current))

    # Clean up single-letter syllables at start
    if len(syllables) > 1 and len(syllables[0]) == 1 and syllables[0] in vowels:
        syllables[0] = syllables[0] + syllables[1]
        syllables = [syllables[0]] + syllables[2:]

    # Return space-separated syllables
    return ' '.join(syllables) if syllables else word


def load_vocabulary(vocab_file: Path) -> List[str]:
    """
    Load vocabulary list from JSONL file.

    Args:
        vocab_file: Path to vocabulary JSONL file

    Returns:
        List of words
    """
    words = []

    with open(vocab_file, 'r') as f:
        for line in f:
            entry = json.loads(line)
            word = entry['output']
            # Filter out very long words or ones with non-alphabetic chars
            if len(word) <= 15 and word.isalpha():
                words.append(word)

    return words


def generate_flash_card_line(word: str) -> str:
    """
    Generate flash card format: "syllables word"

    Args:
        word: Word to generate flash card for

    Returns:
        Flash card line (e.g., "how ev er however")
    """
    syllables = syllabify_word(word)
    return f"{syllables} {word}"


def generate_iterations(words: List[str],
                       num_iterations: int,
                       words_per_iteration: int,
                       seed: int = 42) -> List[str]:
    """
    Generate training iterations with random word selections.

    Args:
        words: Full vocabulary list
        num_iterations: Number of iterations to generate
        words_per_iteration: Words per iteration
        seed: Random seed for reproducibility

    Returns:
        List of iteration texts (one per iteration)
    """
    random.seed(seed)
    iterations = []

    for i in range(num_iterations):
        # Random sample of words for this iteration
        selected_words = random.sample(words, min(words_per_iteration, len(words)))

        # Generate flash cards for selected words
        flash_cards = [generate_flash_card_line(word) for word in selected_words]

        # Join into single iteration text
        iteration_text = '\n'.join(flash_cards)
        iterations.append(iteration_text)

    return iterations


def write_jsonl(iterations: List[str], output_file: Path):
    """
    Write iterations to JSONL file.

    Args:
        iterations: List of iteration texts
        output_file: Path to output JSONL file
    """
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        for iteration_text in iterations:
            entry = {'text': iteration_text}
            f.write(json.dumps(entry) + '\n')


def main():
    """Generate flash cards pedagogy dataset."""
    print("=" * 70)
    print("Flash Cards Level 2 Pedagogy Generator")
    print("=" * 70)
    print()

    # Load vocabulary
    print(f"Loading vocabulary from: {VOCAB_FILE}")
    words = load_vocabulary(VOCAB_FILE)
    print(f"  ✓ Loaded {len(words):,} words")
    print()

    # Test syllabification
    print("Testing syllabification on sample words:")
    test_words = ['however', 'layer', 'vocabulary', 'composition', 'the',
                  'computer', 'education', 'important', 'beautiful', 'teacher']
    for word in test_words[:10]:
        if word in words:
            flash_card = generate_flash_card_line(word)
            print(f"  {flash_card}")
    print()

    # Generate iterations
    print(f"Generating {NUM_ITERATIONS} iterations...")
    print(f"  Words per iteration: {WORDS_PER_ITERATION}")
    print(f"  Random seed: {RANDOM_SEED}")

    iterations = generate_iterations(
        words=words,
        num_iterations=NUM_ITERATIONS,
        words_per_iteration=WORDS_PER_ITERATION,
        seed=RANDOM_SEED
    )

    print(f"  ✓ Generated {len(iterations):,} iterations")
    print()

    # Write to JSONL
    print(f"Writing to: {OUTPUT_FILE}")
    write_jsonl(iterations, OUTPUT_FILE)

    # Verify file
    file_size_kb = OUTPUT_FILE.stat().st_size / 1024
    print(f"  ✓ Wrote {len(iterations):,} iterations ({file_size_kb:.1f} KB)")
    print()

    # Sample output
    print("Sample iteration (first iteration, first 10 words):")
    first_iteration = json.loads(open(OUTPUT_FILE).readline())
    first_lines = first_iteration['text'].split('\n')[:10]
    for i, line in enumerate(first_lines, 1):
        print(f"  {i:2d}. {line}")
    print(f"  ... ({WORDS_PER_ITERATION - 10} more words)")
    print()

    print("=" * 70)
    print("✓ Flash Cards Level 2 Pedagogy Generated Successfully!")
    print("=" * 70)
    print()
    print("Summary:")
    print(f"  Output file: {OUTPUT_FILE}")
    print(f"  Total iterations: {len(iterations):,}")
    print(f"  Words per iteration: {WORDS_PER_ITERATION}")
    print(f"  Total unique words: {len(words):,}")
    print(f"  File size: {file_size_kb:.1f} KB")
    print()
    print("This pedagogy teaches syllable-to-word composition explicitly.")
    print("Each word shown as: 'syl la bles syllables'")


if __name__ == "__main__":
    main()
