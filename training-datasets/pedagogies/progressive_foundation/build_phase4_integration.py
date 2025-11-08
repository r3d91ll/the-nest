#!/usr/bin/env python3
"""
Phase 4 Dataset Builder: Compositional Integration

Generates training data for Layers 0+1+2 together (compositional integration).

Purpose:
- Train all three layers together after individual specialization
- Integrate character → syllable → word composition
- Validate that layers work together effectively
- Create coherent text that exercises full compositional hierarchy

Output: phase4_integration/curriculum.jsonl
Iterations: 2,000 per cycle × 10 cycles = 20,000 total Phase 4 iterations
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


def load_common_syllables():
    """
    Load common English syllables from Phase 2.

    These are the syllables the model learned in Layer 1.
    """
    syllables = [
        # Single letter
        'a', 'I',
        # Two-letter
        'ab', 'ad', 'am', 'an', 'as', 'at', 'be', 'by', 'do', 'go', 'he',
        'if', 'in', 'is', 'it', 'me', 'my', 'no', 'of', 'on', 'or', 'so',
        'to', 'up', 'us', 'we',
        # Three-letter
        'and', 'are', 'but', 'can', 'for', 'had', 'has', 'her', 'his', 'not',
        'one', 'our', 'out', 'the', 'was', 'who', 'you',
        # Common patterns
        'ing', 'tion', 'ness', 'ment', 'able', 'ful', 'less', 'ly', 'er', 'est',
        'com', 'con', 'dis', 'pre', 'pro', 're', 'un', 'en', 'ex', 'de',
        # More patterns
        'al', 'ar', 'ed', 'en', 'er', 'es', 'le', 'ry', 'ty',
        'ba', 'be', 'bi', 'bo', 'bu', 'ca', 'ce', 'ci', 'co', 'cu',
        'da', 'de', 'di', 'do', 'du', 'fa', 'fe', 'fi', 'fo', 'fu',
        'ga', 'ge', 'gi', 'go', 'gu', 'ha', 'he', 'hi', 'ho', 'hu',
        'ja', 'je', 'ji', 'jo', 'ju', 'ka', 'ke', 'ki', 'ko', 'ku',
        'la', 'le', 'li', 'lo', 'lu', 'ma', 'me', 'mi', 'mo', 'mu',
        'na', 'ne', 'ni', 'no', 'nu', 'pa', 'pe', 'pi', 'po', 'pu',
        'ra', 're', 'ri', 'ro', 'ru', 'sa', 'se', 'si', 'so', 'su',
        'ta', 'te', 'ti', 'to', 'tu', 'va', 've', 'vi', 'vo', 'vu',
        'wa', 'we', 'wi', 'wo', 'wu', 'ya', 'ye', 'yi', 'yo', 'yu',
        'za', 'ze', 'zi', 'zo', 'zu',
    ]
    return syllables


def load_1000_common_words():
    """
    Load the 1,000 most common English words from Phase 3.

    These are the words the model learned in Layer 2.
    """
    # Try to load from existing oxford list
    oxford_path = Path(__file__).parent.parent / "oxford_1000.txt"

    if oxford_path.exists():
        with open(oxford_path, 'r') as f:
            words = [line.strip() for line in f if line.strip()]
        return words[:1000]

    # Fallback: Basic common English words
    common_words = [
        # Articles, pronouns, conjunctions
        "the", "a", "an", "and", "or", "but", "if", "because", "when", "where",
        "who", "what", "which", "this", "that", "these", "those", "I", "you",
        "he", "she", "it", "we", "they", "me", "him", "her", "us", "them",

        # Common verbs
        "is", "are", "was", "were", "be", "been", "being", "have", "has", "had",
        "do", "does", "did", "will", "would", "could", "should", "may", "might",
        "must", "can", "go", "get", "make", "know", "think", "see", "come",
        "take", "want", "give", "use", "find", "tell", "ask", "work", "seem",
        "feel", "try", "leave", "call", "need", "become", "help", "show",

        # Common nouns
        "time", "person", "year", "way", "day", "thing", "man", "world", "life",
        "hand", "part", "child", "eye", "woman", "place", "work", "week", "case",
        "point", "government", "company", "number", "group", "problem", "fact",

        # Common adjectives
        "good", "new", "first", "last", "long", "great", "little", "own", "other",
        "old", "right", "big", "high", "different", "small", "large", "next",
        "early", "young", "important", "few", "public", "bad", "same", "able",

        # Common adverbs
        "not", "so", "just", "now", "how", "then", "more", "also", "here", "well",
        "only", "very", "even", "back", "there", "down", "still", "in", "out",
        "up", "on", "about", "than", "into", "over", "after", "all", "some",
    ]

    print("Warning: Using fallback word list. Consider generating oxford_1000.txt first.")
    return common_words


def generate_character_level_text(primitives, length=200):
    """
    Generate character-level text (exercises Layer 0).

    Uses frequency-weighted sampling for realistic distribution.
    """
    # Use simplified frequency weights
    char_weights = {}
    for p in primitives:
        char = chr(p)
        if char.isalpha():
            char_weights[char] = 10 if char.lower() in 'etaoin' else 5
        elif char == ' ':
            char_weights[char] = 20
        elif char in '.,!?':
            char_weights[char] = 3
        else:
            char_weights[char] = 1

    chars = list(char_weights.keys())
    weights = list(char_weights.values())

    # Normalize weights
    total = sum(weights)
    weights = [w / total for w in weights]

    return ''.join(random.choices(chars, weights=weights, k=length))


def generate_syllable_level_text(syllables, count=50):
    """
    Generate syllable-level text (exercises Layer 1).

    Sequences of syllables spaced naturally.
    """
    text = ""
    for _ in range(count):
        syll = random.choice(syllables)
        text += syll + ' '
        if random.random() < 0.15:
            text += '\n'
    return text


def generate_word_level_text(words, count=100):
    """
    Generate word-level text (exercises Layer 2).

    Natural sequences of common words.
    """
    text = ""
    for _ in range(count):
        word = random.choice(words)
        text += word + ' '
        if random.random() < 0.10:
            text += '\n'
    return text


def generate_compositional_sentences(words, count=10):
    """
    Generate simple sentences showing full compositional hierarchy.

    Character primitives → syllables → words → sentences.

    These are simple but grammatically coherent sentences.
    """
    # Common sentence templates
    templates = [
        lambda: f"{random.choice(['The', 'A', 'An'])} {random.choice(words)} {random.choice(['is', 'was'])} {random.choice(words)}.",
        lambda: f"{random.choice(['I', 'You', 'We', 'They'])} {random.choice(words)} {random.choice(['the', 'a', 'an'])} {random.choice(words)}.",
        lambda: f"{random.choice(words)} {random.choice(['and', 'or', 'but'])} {random.choice(words)} {random.choice(['are', 'were'])} {random.choice(words)}.",
        lambda: f"{random.choice(['This', 'That'])} {random.choice(words)} {random.choice(['can', 'could', 'will'])} {random.choice(words)}.",
    ]

    text = ""
    for _ in range(count):
        template = random.choice(templates)
        try:
            sentence = template()
            text += sentence + ' '
            if random.random() < 0.3:
                text += '\n'
        except:
            # If template fails, just concatenate words
            text += ' '.join(random.sample(words, 5)) + '. '

    return text


def generate_hierarchical_breakdown(word):
    """
    Show explicit hierarchical breakdown: word → syllables → characters.

    Example: "computer" → "com-pu-ter" → "c o m p u t e r"

    This explicitly shows the compositional structure.
    """
    text = ""

    # Show word
    text += word + ' '

    # Show syllable boundaries (simplified heuristic)
    syllables = []
    current = ""
    for i, char in enumerate(word):
        current += char
        # Break on vowel followed by consonant (simplified)
        if char in 'aeiou' and i < len(word) - 1 and word[i+1] not in 'aeiou':
            syllables.append(current)
            current = ""
    if current:
        syllables.append(current)

    if len(syllables) > 1:
        text += '-'.join(syllables) + ' '

    # Show character breakdown
    text += ' '.join(list(word)) + ' '

    return text


def build_phase4_iteration():
    """
    Build a single Phase 4 training example for Layers 0+1+2 together.

    Integrates all three compositional levels:
    1. Character sequences (Layer 0)
    2. Syllable patterns (Layer 1)
    3. Word formation (Layer 2)
    4. Compositional sentences (all layers)
    5. Hierarchical breakdowns (explicit composition)

    Returns:
        str: Complete training text for one iteration
    """
    primitives = get_85_core_primitives()
    syllables = load_common_syllables()
    words = load_1000_common_words()

    text = ""

    # 1. Character-level text (20% of content)
    text += generate_character_level_text(primitives, length=200)
    text += '\n\n'

    # 2. Syllable-level text (20% of content)
    text += generate_syllable_level_text(syllables, count=50)
    text += '\n\n'

    # 3. Word-level text (20% of content)
    text += generate_word_level_text(words, count=80)
    text += '\n\n'

    # 4. Compositional sentences (30% of content)
    text += generate_compositional_sentences(words, count=20)
    text += '\n\n'

    # 5. Hierarchical breakdowns (10% of content)
    # Show explicit composition for random words
    sample_words = random.sample(words, min(15, len(words)))
    for word in sample_words:
        if len(word) > 3:  # Only for words long enough to show structure
            text += generate_hierarchical_breakdown(word)
            if random.random() < 0.2:
                text += '\n'

    return text


def main():
    print("="*80)
    print("Phase 4 Dataset Builder: Compositional Integration")
    print("="*80)

    # Load all vocabulary from previous phases
    primitives = get_85_core_primitives()
    syllables = load_common_syllables()
    words = load_1000_common_words()

    print(f"\nVocabulary loaded:")
    print(f"  Primitives: {len(primitives)} characters")
    print(f"  Syllables: {len(syllables)} patterns")
    print(f"  Words: {len(words)} common words")

    # Output directory
    output_dir = Path(__file__).parent / "phase4_integration"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "curriculum.jsonl"

    # Generate 20,000 iterations (2,000 per cycle × 10 cycles)
    num_iterations = 20000

    print(f"\nGenerating {num_iterations:,} iterations...")
    print(f"Output: {output_file}")

    examples = []
    for i in range(num_iterations):
        text = build_phase4_iteration()
        examples.append({'text': text})

        if (i + 1) % 2000 == 0:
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
    print(f"Phase 4 Dataset Complete!")
    print(f"  Iterations: {len(examples):,}")
    print(f"  File size: {file_size / 1024 / 1024:.2f} MB")
    print(f"  Location: {output_file}")

    # Sample
    sample_text = examples[0]['text']
    print(f"\nSample (first 600 chars of iteration 1):")
    print(f"{sample_text[:600]}")
    print(f"...")
    print(f"\n(Total iteration length: {len(sample_text):,} chars)")

    # Content analysis
    all_text = ''.join([ex['text'] for ex in examples[:100]])  # Sample first 100
    word_tokens = all_text.split()
    word_counts = Counter(word_tokens)
    top_15 = word_counts.most_common(15)
    print(f"\nTop 15 most common tokens in dataset:")
    for token, count in top_15:
        print(f"  {token}: {count:,}")

    print(f"\n{'='*80}")
    print("✓ Phase 4 integration dataset ready for Layers 0+1+2 training")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
