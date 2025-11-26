#!/usr/bin/env python3
"""
Generate Phase 3 Language content (2,500 iterations).

Phase 3: Middle School vocabulary building
- 80 unique words per iteration
- More complex vocabulary (3-5 syllables, technical terms)
- NO preamble (testing Hebbian weight locking)
- Uses same Wiktionary cache as Phase 2
"""

import json
import random
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "phase3_language"
WIKTIONARY_CACHE = BASE_DIR / "wiktionary_cache.json"

def load_vocabulary():
    """Load vocabulary from cache."""
    if not WIKTIONARY_CACHE.exists():
        print(f"ERROR: {WIKTIONARY_CACHE} not found!")
        print("Run generate_vocabulary_iterations.py first.")
        return []

    print(f"Loading vocabulary from {WIKTIONARY_CACHE}...")
    with open(WIKTIONARY_CACHE, 'r', encoding='utf-8') as f:
        vocab = json.load(f)

    vocab_list = list(vocab.values())
    print(f"  ✓ Loaded {len(vocab_list):,} vocabulary entries")
    return vocab_list

def format_vocabulary_entry(entry):
    """Format a vocabulary entry for training."""
    return f"{entry['word']} | {entry['syllabification']} | {entry['ipa']} | {entry['definition']} | {entry['example']}"

def filter_complex_vocabulary(vocab_list):
    """
    Filter for Phase 3: more complex words (3+ syllables preferred).

    Phase 3 focuses on:
    - Technical vocabulary
    - Academic terms
    - Multi-syllable words
    - Domain-specific language
    """
    complex_vocab = []

    for entry in vocab_list:
        word = entry['word']
        syllables = entry['syllabification'].count('·') + 1

        # Prefer 3+ syllable words for Phase 3
        if syllables >= 3:
            complex_vocab.append(entry)
        # Also include 2-syllable words if they're longer (8+ chars)
        elif syllables == 2 and len(word) >= 8:
            complex_vocab.append(entry)

    # If we don't have enough complex words, supplement with remaining
    if len(complex_vocab) < 100000:
        remaining = [e for e in vocab_list if e not in complex_vocab]
        complex_vocab.extend(remaining[:100000 - len(complex_vocab)])

    return complex_vocab

def generate_phase3_language_iteration(iteration_idx: int, vocab_list: list, words_per_iter: int = 80) -> str:
    """
    Generate Phase 3 language iteration.

    Args:
        iteration_idx: 0-2,499 (within Phase 3 language domain)
        vocab_list: Vocabulary entries
        words_per_iter: Words per iteration (default: 80)

    Returns:
        Iteration content (~16KB, NO preamble)
    """
    # Deterministic selection based on iteration
    # Offset from Phase 2 to ensure different words
    offset = 300000  # Phase 2 used first 300K word exposures
    start_idx = (offset + iteration_idx * words_per_iter) % len(vocab_list)

    selected = []
    for i in range(words_per_iter):
        idx = (start_idx + i) % len(vocab_list)
        selected.append(vocab_list[idx])

    # Format entries
    lines = [format_vocabulary_entry(entry) for entry in selected]
    content = "\n".join(lines) + "\n"

    return content

def main():
    print("=" * 70)
    print("Phase 3 Language Generation")
    print("=" * 70)
    print()
    print("Target: 2,500 iterations (80 words each)")
    print("Focus: Complex vocabulary (3+ syllables, technical terms)")
    print("Preamble: NONE (testing Hebbian weight locking)")
    print()

    # Load vocabulary
    vocab = load_vocabulary()
    if not vocab:
        print("ERROR: No vocabulary available. Exiting.")
        return

    # Filter for complex words
    print("Filtering for complex vocabulary...")
    complex_vocab = filter_complex_vocabulary(vocab)
    print(f"  ✓ {len(complex_vocab):,} complex words available")
    print()

    # Shuffle for variety
    random.seed(43)  # Different seed from Phase 2
    random.shuffle(complex_vocab)

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Generate iterations
    print("Generating iterations...")
    print("-" * 70)

    for iteration in range(2500):
        content = generate_phase3_language_iteration(iteration, complex_vocab, words_per_iter=80)

        filepath = OUTPUT_DIR / f"iteration_{iteration:05d}.txt"
        filepath.write_text(content, encoding='utf-8')

        if (iteration + 1) % 500 == 0:
            print(f"  Generated {iteration + 1:,} / 2,500 iterations...")

    print()
    print("=" * 70)
    print("✓ Phase 3 Language Generation Complete")
    print("=" * 70)
    print(f"  Output: {OUTPUT_DIR}/")
    print(f"  Files: 2,500 iterations")

    # Sample file stats
    sample = OUTPUT_DIR / "iteration_00000.txt"
    if sample.exists():
        size = sample.stat().st_size
        print(f"  Sample size: {size:,} bytes (~{size/1024:.1f}KB)")

    print()
    print("Note: NO preamble in Phase 3 - testing Hebbian weight locking!")

if __name__ == "__main__":
    main()
