#!/usr/bin/env python3
"""
Phase 1 Dataset Builder: Pure Character Sequences

Generates training data for Layer 0 (character primitive recognition).

Purpose:
- Train Layer 0 to recognize individual characters with 99.9%+ accuracy
- Establish perfect primitive representations
- Create foundation for syllable and word composition

Output: phase1_characters/curriculum.jsonl
Iterations: 3,000 per cycle × 10 cycles = 30,000 total Phase 1 iterations
"""

import json
import random
from pathlib import Path
from collections import Counter


def get_85_core_primitives():
    """Get 85 core English ASCII primitives."""
    all_printable = list(range(32, 127))
    programming_symbols = [35, 36, 37, 38, 64, 92, 94, 96, 124, 126]  # # $ % & @ \ ^ ` | ~
    primitives = [c for c in all_printable if c not in programming_symbols]
    return primitives


def get_character_frequency_distribution():
    """
    Get realistic English character frequency distribution.

    Based on typical English text frequency.
    """
    # Approximate English letter frequencies
    freq_map = {
        'e': 12.7, 't': 9.1, 'a': 8.2, 'o': 7.5, 'i': 7.0, 'n': 6.7,
        's': 6.3, 'h': 6.1, 'r': 6.0, 'd': 4.3, 'l': 4.0, 'c': 2.8,
        'u': 2.8, 'm': 2.4, 'w': 2.4, 'f': 2.2, 'g': 2.0, 'y': 2.0,
        'p': 1.9, 'b': 1.5, 'v': 1.0, 'k': 0.8, 'j': 0.15, 'x': 0.15,
        'q': 0.10, 'z': 0.07
    }

    # Normalize to probabilities
    total = sum(freq_map.values())
    char_probs = {char: freq / total for char, freq in freq_map.items()}

    # Add uppercase (same distribution, lower probability)
    for char in 'abcdefghijklmnopqrstuvwxyz':
        char_probs[char.upper()] = char_probs[char] * 0.15  # Uppercase 15% as common

    # Add common punctuation and space
    char_probs[' '] = 0.20  # Space is most common
    char_probs['.'] = 0.03
    char_probs[','] = 0.03
    char_probs['!'] = 0.005
    char_probs['?'] = 0.005
    char_probs["'"] = 0.02
    char_probs['"'] = 0.01
    char_probs['-'] = 0.01

    # Add digits (less common)
    for digit in '0123456789':
        char_probs[digit] = 0.005

    return char_probs


def generate_random_character_sequence(length=200, char_probs=None):
    """
    Generate random character sequence with realistic frequency distribution.

    Args:
        length: Number of characters to generate
        char_probs: Dictionary of {char: probability}

    Returns:
        str: Random character sequence
    """
    if char_probs is None:
        char_probs = get_character_frequency_distribution()

    chars = list(char_probs.keys())
    probs = list(char_probs.values())

    # Normalize probabilities
    total_prob = sum(probs)
    probs = [p / total_prob for p in probs]

    sequence = random.choices(chars, weights=probs, k=length)
    return ''.join(sequence)


def generate_character_repetition_pattern(primitives, repetitions=50):
    """
    Generate pattern with each primitive repeated multiple times.

    Purpose: Ensure model sees each character many times for Hebbian learning.

    Args:
        primitives: List of character codes
        repetitions: How many times to repeat each character

    Returns:
        str: Pattern with all primitives repeated
    """
    text = ""
    prim_chars = [chr(p) for p in primitives]
    random.shuffle(prim_chars)

    for char in prim_chars:
        text += char * repetitions + ' '

    return text


def generate_character_prediction_task():
    """
    Generate character prediction tasks (predict next character).

    Format: "The quick brown f" → predict "o"
    """
    char_probs = get_character_frequency_distribution()
    chars = list(char_probs.keys())

    # Generate sequence with high correlation
    text = ""
    for _ in range(30):  # 30 characters
        # Pick random character
        char = random.choice(chars)
        # Repeat 2-5 times to create prediction patterns
        repeat_count = random.randint(2, 5)
        text += char * repeat_count + ' '

    return text


def build_phase1_iteration():
    """
    Build a single Phase 1 training example for Layer 0.

    Combines multiple character learning strategies:
    1. Random sequences (realistic frequency)
    2. Repetition patterns (Hebbian learning)
    3. Prediction tasks (context learning)

    Returns:
        str: Complete training text for one iteration
    """
    primitives = get_85_core_primitives()
    char_probs = get_character_frequency_distribution()

    text = ""

    # 1. Primitive repetition (50% of content)
    text += generate_character_repetition_pattern(primitives, repetitions=30)
    text += '\n'

    # 2. Random realistic sequences (30% of content)
    for _ in range(3):
        text += generate_random_character_sequence(length=150, char_probs=char_probs)
        text += '\n'

    # 3. Character prediction tasks (20% of content)
    for _ in range(5):
        text += generate_character_prediction_task()
        text += '\n'

    return text


def main():
    print("="*80)
    print("Phase 1 Dataset Builder: Pure Character Sequences")
    print("="*80)

    primitives = get_85_core_primitives()
    print(f"\nCore primitives: {len(primitives)}")
    print(f"Characters: {''.join([chr(p) for p in primitives[:20]])}...")

    # Output directory
    output_dir = Path(__file__).parent / "phase1_characters"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "curriculum.jsonl"

    # Generate 30,000 iterations (3,000 per cycle × 10 cycles)
    # Note: Same data will be used in all 10 cycles, but Layer 0 will learn progressively better
    num_iterations = 30000

    print(f"\nGenerating {num_iterations:,} iterations...")
    print(f"Output: {output_file}")

    examples = []
    for i in range(num_iterations):
        text = build_phase1_iteration()
        examples.append({'text': text})

        if (i + 1) % 3000 == 0:
            print(f"  {i + 1:5d}/{num_iterations:,} iterations generated")

    # Write JSONL
    print("\nWriting to disk...")
    with open(output_file, 'w', encoding='utf-8') as f:
        for example in examples:
            json.dump(example, f, ensure_ascii=False)
            f.write('\n')

    # Stats
    file_size = output_file.stat().st_size
    print(f"\n{'='*80}")
    print(f"Phase 1 Dataset Complete!")
    print(f"  Iterations: {len(examples):,}")
    print(f"  File size: {file_size / 1024 / 1024:.2f} MB")
    print(f"  Location: {output_file}")

    # Sample
    sample_text = examples[0]['text']
    print(f"\nSample (first 500 chars of iteration 1):")
    print(f"{sample_text[:500]}")
    print(f"...")
    print(f"\n(Total iteration length: {len(sample_text):,} chars)")

    # Character distribution analysis
    all_text = ''.join([ex['text'] for ex in examples[:100]])  # Sample first 100
    char_counts = Counter(all_text)
    top_10 = char_counts.most_common(10)
    print(f"\nTop 10 most common characters in dataset:")
    for char, count in top_10:
        display_char = repr(char) if char in [' ', '\n'] else char
        print(f"  {display_char}: {count:,}")

    print(f"\n{'='*80}")
    print("✓ Phase 1 character dataset ready for Layer 0 training")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
