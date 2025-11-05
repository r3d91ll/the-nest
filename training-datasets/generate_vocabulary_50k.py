#!/usr/bin/env python3
"""
Generate 50,000 word vocabulary for L2 rotation.

This vocabulary will be rotated through across iterations,
forcing the model to learn compositional understanding rather
than memorizing specific words.
"""

import json
import random
from pathlib import Path
from typing import List

# Common English words by frequency (we'll generate a comprehensive list)
# Including: common words, academic vocabulary, technical terms, etc.

def load_common_words() -> List[str]:
    """Load common English words from various categories."""
    words = set()

    # Basic 1000 most common words
    basic_words = [
        "the", "be", "to", "of", "and", "a", "in", "that", "have", "I",
        "it", "for", "not", "on", "with", "he", "as", "you", "do", "at",
        # ... (continuing with frequency lists)
    ]

    # For a real implementation, we'd load from a comprehensive word list
    # For now, we'll generate programmatically

    # Add common prefixes + roots + suffixes
    prefixes = ["un", "re", "in", "dis", "en", "non", "pre", "post", "anti", "de"]
    roots = ["act", "form", "port", "dict", "scrib", "spec", "struct", "tract", "vert", "vis"]
    suffixes = ["tion", "ness", "ment", "able", "ible", "al", "ial", "ed", "ing", "ly"]

    # Generate combinations
    for prefix in prefixes:
        for root in roots:
            for suffix in suffixes:
                words.add(f"{prefix}{root}{suffix}")
                words.add(f"{root}{suffix}")
                words.add(f"{prefix}{root}")

    # Add academic vocabulary
    academic = [
        "analyze", "synthesize", "evaluate", "hypothesis", "theory", "evidence",
        "argument", "conclusion", "premise", "inference", "deduction", "induction",
        # ... more academic words
    ]
    words.update(academic)

    # Add technical terms
    technical = [
        "algorithm", "function", "variable", "parameter", "iterate", "recursive",
        "compile", "execute", "debug", "optimize", "efficiency", "complexity",
        # ... more technical terms
    ]
    words.update(technical)

    # Add common nouns
    nouns = [
        "person", "place", "thing", "time", "way", "day", "man", "world", "life", "hand",
        "part", "child", "eye", "woman", "place", "work", "week", "case", "point", "government",
        # ... more nouns
    ]
    words.update(nouns)

    # Add common verbs
    verbs = [
        "make", "know", "get", "give", "think", "take", "see", "come", "want", "use",
        "find", "tell", "ask", "work", "seem", "feel", "leave", "call", "create", "build",
        # ... more verbs
    ]
    words.update(verbs)

    # Add common adjectives
    adjectives = [
        "good", "new", "first", "last", "long", "great", "little", "own", "other", "old",
        "right", "big", "high", "different", "small", "large", "next", "early", "young", "important",
        # ... more adjectives
    ]
    words.update(adjectives)

    return list(words)


def generate_50k_vocabulary() -> List[str]:
    """Generate comprehensive 50,000 word vocabulary."""
    print("Generating 50,000 word vocabulary...")

    words = set()

    # Read from /usr/share/dict/words if available
    dict_path = Path("/usr/share/dict/words")
    if dict_path.exists():
        print(f"Reading from {dict_path}")
        with open(dict_path) as f:
            for line in f:
                word = line.strip().lower()
                if 3 <= len(word) <= 15 and word.isalpha():  # reasonable length, alphabetic
                    words.add(word)

    if len(words) >= 50000:
        vocab = sorted(list(words))[:50000]
        print(f"✅ Loaded {len(vocab)} words from system dictionary")
        return vocab

    # Fallback: generate programmatically
    print(f"System dictionary provided {len(words)} words, generating more programmatically...")
    words = set(load_common_words())

    # Generate more words to reach 50k
    alphabet = "abcdefghijklmnopqrstuvwxyz"
    syllables = ["ba", "ca", "da", "fa", "ga", "ha", "ja", "ka", "la", "ma",
                 "na", "pa", "ra", "sa", "ta", "va", "wa", "ya", "za",
                 "be", "ce", "de", "fe", "ge", "he", "je", "ke", "le", "me",
                 "ne", "pe", "re", "se", "te", "ve", "we", "ye", "ze"]

    # Generate 2-syllable words
    for s1 in syllables:
        for s2 in syllables:
            words.add(f"{s1}{s2}")
            if len(words) >= 50000:
                break
        if len(words) >= 50000:
            break

    # Generate 3-syllable words
    for s1 in syllables[:20]:
        for s2 in syllables[:20]:
            for s3 in syllables[:20]:
                words.add(f"{s1}{s2}{s3}")
                if len(words) >= 50000:
                    break
            if len(words) >= 50000:
                break
        if len(words) >= 50000:
            break

    vocab = sorted(list(words))[:50000]
    print(f"✅ Generated {len(vocab)} words")
    return vocab


def create_vocabulary_jsonl(vocab: List[str], output_file: Path):
    """Create JSONL dataset from vocabulary."""
    print(f"\nCreating JSONL dataset: {output_file}")

    with open(output_file, 'w') as f:
        for word in vocab:
            # Simple format: just the word
            example = {
                "input": f"Word: {word}",
                "output": word,
                "level": 2,
                "level_name": "Vocabulary",
                "task": "word"
            }
            f.write(json.dumps(example) + '\n')

    print(f"✅ Saved {len(vocab)} words to {output_file}")


def main():
    print("=" * 70)
    print("50K VOCABULARY GENERATION FOR L2 ROTATION")
    print("=" * 70)
    print()

    # Generate vocabulary
    vocab = generate_50k_vocabulary()

    # Save to JSONL
    output_file = Path(__file__).parent / "vocabulary_50k.jsonl"
    create_vocabulary_jsonl(vocab, output_file)

    print()
    print("=" * 70)
    print("VOCABULARY DATASET COMPLETE")
    print("=" * 70)
    print()
    print("This vocabulary will be rotated through at L2:")
    print("- Different subset each iteration")
    print("- Forces compositional learning (can't just memorize)")
    print("- Model must decompose words into syllables/characters")
    print("=" * 70)


if __name__ == "__main__":
    main()
