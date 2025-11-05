#!/usr/bin/env python3
"""
Build Complete Vocabulary with Proper Syllabification

Extract ALL unique words from the training corpus and syllabify them
using an LLM (Ollama) to ensure proper syllable breakdown.

This creates a complete vocabulary demonstrating how English syllables
compose into words, including 4-letter syllables like "tion", "ough", etc.
"""

import json
import re
import sys
from pathlib import Path
from collections import Counter
import subprocess
import time

PEDAGOGY_DIR = Path(__file__).parent
OUTPUT_DIR = PEDAGOGY_DIR / "complete_vocabulary"
OUTPUT_DIR.mkdir(exist_ok=True)

# Corpus paths
L3_PATH = PEDAGOGY_DIR / "L3-L5_easypeasy/level3/data/combined.jsonl"
L4_PATH = PEDAGOGY_DIR / "L3-L5_easypeasy/level4/data/combined.jsonl"
L5_PATH = PEDAGOGY_DIR / "L3-L5_easypeasy/level5/data/combined.jsonl"

# Ollama model for syllabification
OLLAMA_MODEL = "qwen2.5:3b"  # Fast, good at following instructions


def load_corpus_texts():
    """Load all corpus texts from Level 3-5."""
    print("Loading corpus texts...")
    texts = []
    for path in [L3_PATH, L4_PATH, L5_PATH]:
        print(f"  Loading {path.name}...")
        with open(path, 'r') as f:
            for line in f:
                entry = json.loads(line)
                text = entry.get('text', '')
                if text.strip():
                    texts.append(text)
    print(f"  ✓ Loaded {len(texts)} texts\n")
    return texts


def extract_all_words(texts):
    """Extract ALL unique words from corpus texts."""
    print("Extracting unique words...")
    word_counter = Counter()

    for text in texts:
        # Extract words (lowercase, alphabetic only)
        words = re.findall(r'\b[a-z]+\b', text.lower())
        word_counter.update(words)

    print(f"  ✓ Found {len(word_counter)} unique words")
    print(f"  ✓ Total word occurrences: {sum(word_counter.values()):,}\n")

    return word_counter


def syllabify_with_ollama(word, max_retries=3):
    """
    Syllabify a word using Ollama LLM.

    Returns syllables as list (e.g., ["con", "struc", "ted"])
    """
    prompt = f"""Syllabify this English word: {word}

Rules:
- Split into syllables with spaces
- Use standard English syllabification rules
- Examples:
  - "alice" → "a li ce"
  - "constructed" → "con struc ted"
  - "through" → "through" (one syllable)
  - "beautiful" → "beau ti ful"

Word: {word}
Syllables (space-separated):"""

    for attempt in range(max_retries):
        try:
            result = subprocess.run(
                ["ollama", "run", OLLAMA_MODEL, prompt],
                capture_output=True,
                text=True,
                timeout=10
            )

            if result.returncode == 0:
                response = result.stdout.strip()

                # Extract just the syllables (first line of response)
                syllables_line = response.split('\n')[0].strip()

                # Clean up response
                syllables_line = syllables_line.lower()
                syllables_line = re.sub(r'[^a-z\s]', '', syllables_line)

                # Split into syllables
                syllables = syllables_line.split()

                # Validate: syllables should reconstruct the word
                reconstructed = ''.join(syllables)
                if reconstructed == word:
                    return syllables
                else:
                    # Fallback: simple split
                    return simple_syllabify(word)

        except (subprocess.TimeoutExpired, Exception) as e:
            print(f"    Warning: Ollama error for '{word}': {e}")
            time.sleep(1)  # Brief pause before retry

    # Fallback after all retries
    print(f"    Fallback: Using simple syllabification for '{word}'")
    return simple_syllabify(word)


def simple_syllabify(word):
    """
    Fallback: Simple syllabification (2-3 character chunks).
    """
    syllables = []
    i = 0
    while i < len(word):
        if i + 3 <= len(word):
            syllables.append(word[i:i+3])
            i += 3
        elif i + 2 <= len(word):
            syllables.append(word[i:i+2])
            i += 2
        else:
            syllables.append(word[i])
            i += 1
    return syllables


def batch_syllabify_words(word_list, batch_size=100):
    """
    Syllabify a list of words in batches with progress reporting.
    """
    print(f"Syllabifying {len(word_list)} words using {OLLAMA_MODEL}...")
    print(f"  (Batch size: {batch_size}, estimated time: ~{len(word_list)//batch_size} minutes)\n")

    syllabified = {}
    total = len(word_list)

    for i, word in enumerate(word_list):
        if (i + 1) % batch_size == 0:
            print(f"  Progress: {i+1}/{total} words ({100*(i+1)//total}%)")

        syllables = syllabify_with_ollama(word)
        syllabified[word] = syllables

    print(f"\n  ✓ Syllabified {len(syllabified)} words")
    return syllabified


def save_vocabulary(syllabified_words, word_counter):
    """
    Save vocabulary in flash card format:
    word syl la bles word
    """
    # Sort by frequency (most common first)
    sorted_words = sorted(
        syllabified_words.keys(),
        key=lambda w: word_counter[w],
        reverse=True
    )

    output_path = OUTPUT_DIR / "complete_vocabulary.txt"

    print(f"\nSaving vocabulary to {output_path}...")

    with open(output_path, 'w') as f:
        f.write("=== COMPLETE VOCABULARY ===\n")

        for word in sorted_words:
            syllables = syllabified_words[word]
            syllable_str = " ".join(syllables)

            # Flash card format: word syl la bles word
            line = f"{word} {syllable_str} {word}\n"
            f.write(line)

    print(f"  ✓ Saved {len(sorted_words)} vocabulary entries")
    print(f"  ✓ File size: {output_path.stat().st_size:,} bytes")

    # Save statistics
    stats_path = OUTPUT_DIR / "vocabulary_stats.json"
    stats = {
        "total_words": len(sorted_words),
        "total_occurrences": sum(word_counter[w] for w in sorted_words),
        "top_10_words": [
            {"word": w, "count": word_counter[w], "syllables": " ".join(syllabified_words[w])}
            for w in sorted_words[:10]
        ],
        "syllable_distribution": {
            "1_syllable": sum(1 for w in sorted_words if len(syllabified_words[w]) == 1),
            "2_syllables": sum(1 for w in sorted_words if len(syllabified_words[w]) == 2),
            "3_syllables": sum(1 for w in sorted_words if len(syllabified_words[w]) == 3),
            "4_syllables": sum(1 for w in sorted_words if len(syllabified_words[w]) == 4),
            "5+_syllables": sum(1 for w in sorted_words if len(syllabified_words[w]) >= 5),
        }
    }

    with open(stats_path, 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"  ✓ Statistics saved to {stats_path}")

    return output_path, stats


def main():
    print("="*70)
    print("BUILD COMPLETE VOCABULARY WITH PROPER SYLLABIFICATION")
    print("="*70)
    print()
    print("This will:")
    print("  1. Extract ALL unique words from corpus (Level 3-5)")
    print("  2. Syllabify each word using Ollama LLM")
    print("  3. Save in flash card format: word syl la bles word")
    print()
    print("Why this matters:")
    print("  - Demonstrates proper English syllable structure")
    print("  - Shows 4-letter syllables (tion, ough, etc.)")
    print("  - Teaches word construction rules")
    print()

    # Load corpus
    texts = load_corpus_texts()

    # Extract all unique words
    word_counter = extract_all_words(texts)

    # Get word list (all unique words)
    word_list = list(word_counter.keys())

    print(f"Total unique words to syllabify: {len(word_list)}")
    print()

    # Confirm before proceeding (this will take time)
    if '--yes' not in sys.argv:
        response = input(f"Proceed with syllabifying {len(word_list)} words? This may take 30-60 minutes. (y/n): ")
        if response.lower() != 'y':
            print("Aborted.")
            return
    else:
        print(f"Auto-confirmed (--yes flag): Proceeding with {len(word_list)} words...")

    print()

    # Syllabify all words
    syllabified_words = batch_syllabify_words(word_list, batch_size=100)

    # Save vocabulary
    output_path, stats = save_vocabulary(syllabified_words, word_counter)

    print()
    print("="*70)
    print("✓ COMPLETE VOCABULARY BUILT")
    print("="*70)
    print()
    print(f"Output: {output_path}")
    print(f"Total words: {stats['total_words']}")
    print()
    print("Syllable distribution:")
    for key, count in stats['syllable_distribution'].items():
        print(f"  {key}: {count} words")
    print()
    print("Top 10 words:")
    for entry in stats['top_10_words']:
        print(f"  {entry['word']:15} ({entry['count']:4} occurrences) → {entry['syllables']}")
    print()
    print("Next steps:")
    print("  1. Review output: cat complete_vocabulary/complete_vocabulary.txt | head -50")
    print("  2. Update build_correct_foundation.py to use this vocabulary")
    print("  3. Regenerate foundation.txt")
    print("  4. Restart training with --clean-start")


if __name__ == "__main__":
    main()
