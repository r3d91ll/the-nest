#!/usr/bin/env python3
"""
Generate L1 Elementary Syllable Dataset

Creates ~15k syllable samples for curriculum level 1.
Syllables follow basic phonetic patterns: CV (consonant-vowel).

Output: training-datasets/syllables.jsonl
"""

import json
import random
from pathlib import Path
from typing import List

# Consonants (20)
CONSONANTS = list("bcdfghjklmnpqrstvwxyz")

# Vowels (5 + common vowel combinations)
SIMPLE_VOWELS = list("aeiou")
VOWEL_COMBOS = ["ai", "ay", "ea", "ee", "ie", "oa", "oo", "ou", "ow", "ue", "ui"]

# Common syllable patterns
def generate_cv_syllables() -> List[str]:
    """Generate consonant-vowel syllables (ba, be, bi, etc.)"""
    syllables = []
    for c in CONSONANTS:
        for v in SIMPLE_VOWELS:
            syllables.append(c + v)
    return syllables


def generate_cvc_syllables() -> List[str]:
    """Generate consonant-vowel-consonant syllables (bat, bed, big, etc.)"""
    syllables = []
    consonant_endings = list("bdgklmnprst")  # Common ending consonants

    # Sample representative CVC patterns
    for c1 in random.sample(CONSONANTS, 15):
        for v in SIMPLE_VOWELS:
            for c2 in random.sample(consonant_endings, 3):
                syllables.append(c1 + v + c2)

    return syllables


def generate_vowel_combo_syllables() -> List[str]:
    """Generate syllables with vowel combinations (boat, free, etc.)"""
    syllables = []
    for c in random.sample(CONSONANTS, 15):
        for vc in VOWEL_COMBOS:
            syllables.append(c + vc)
            # Also with ending consonant
            for end in random.sample(list("dst"), 1):
                syllables.append(c + vc + end)

    return syllables


def generate_simple_words() -> List[str]:
    """Generate simple common words for L1"""
    return [
        # Animals
        "cat", "dog", "bee", "cow", "pig", "hen", "owl", "bat",
        # Objects
        "hat", "bag", "cup", "pen", "box", "key", "toy", "car",
        # Actions
        "run", "sit", "hop", "eat", "see", "go", "get", "put",
        # Colors
        "red", "blue", "pink", "gold",
        # Numbers
        "one", "two", "six", "ten",
        # Common
        "the", "and", "for", "you", "can", "has", "is", "it",
    ]


def create_learning_examples(syllables: List[str]) -> List[dict]:
    """Create question-answer pairs for syllables"""
    examples = []

    for syllable in syllables:
        # Type 1: "What sound do these letters make? {syllable}"
        examples.append({
            "input": f"What sound do these letters make? {syllable}",
            "output": syllable,
            "level": 1,
            "level_name": "Elementary",
            "task": "phonics"
        })

        # Type 2: "Spell the sound: {syllable}"
        examples.append({
            "input": f"Spell the sound: {syllable}",
            "output": syllable,
            "level": 1,
            "level_name": "Elementary",
            "task": "spelling"
        })

        # Type 3: "Read: {syllable}"
        examples.append({
            "input": f"Read: {syllable}",
            "output": syllable,
            "level": 1,
            "level_name": "Elementary",
            "task": "reading"
        })

    return examples


def main():
    """Generate syllable dataset"""
    print("=" * 70)
    print("L1 ELEMENTARY SYLLABLE DATASET GENERATION")
    print("=" * 70)
    print()

    # Generate syllables
    print("📝 Generating syllables...")
    cv_syllables = generate_cv_syllables()
    print(f"   CV syllables: {len(cv_syllables)}")

    cvc_syllables = generate_cvc_syllables()
    print(f"   CVC syllables: {len(cvc_syllables)}")

    vowel_combo = generate_vowel_combo_syllables()
    print(f"   Vowel combo syllables: {len(vowel_combo)}")

    simple_words = generate_simple_words()
    print(f"   Simple words: {len(simple_words)}")

    # Combine all
    all_syllables = cv_syllables + cvc_syllables + vowel_combo + simple_words
    print(f"   Total unique syllables: {len(all_syllables)}")

    # Create learning examples (3 examples per syllable)
    print("\n📝 Creating learning examples...")
    examples = create_learning_examples(all_syllables)
    print(f"   Total examples: {len(examples)}")

    # Shuffle
    random.shuffle(examples)

    # Save to JSONL
    output_file = Path(__file__).parent / "syllables.jsonl"
    print(f"\n💾 Saving to {output_file}...")
    with open(output_file, 'w') as f:
        for example in examples:
            f.write(json.dumps(example) + '\n')

    print(f"   ✅ Saved {len(examples)} examples")

    # Show sample
    print("\n📊 Sample examples:")
    for i, example in enumerate(random.sample(examples, 5)):
        print(f"   {i+1}. Input: {example['input']}")
        print(f"      Output: {example['output']}")
        print(f"      Task: {example['task']}")
        print()

    print("=" * 70)
    print("L1 SYLLABLE DATASET COMPLETE")
    print("=" * 70)


if __name__ == "__main__":
    main()
