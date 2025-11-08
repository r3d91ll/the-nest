#!/usr/bin/env python3
"""
Phase 3 Dataset Builder: 1,000 Common Words

Generates training data for Layer 2 (word formation from syllables).

Purpose:
- Train Layer 2 to learn word composition from syllable patterns
- Use the same 1,000 words consistently across all 100K iterations
- Include syllable boundary annotations for compositional learning

Output: phase3_words/curriculum.jsonl
Iterations: 2,000 per cycle × 10 cycles = 20,000 total Phase 3 iterations
"""

import json
import random
from pathlib import Path
from collections import Counter


def load_1000_common_words():
    """
    Load the 1,000 most common English words.

    Uses the oxford_1000.txt list we generated earlier.
    If not found, generates a basic common word list.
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

    # Extend to 1000 words (this is a simplified version)
    # In production, we'd use the full oxford_1000.txt
    print("Warning: Using fallback word list. Consider generating oxford_1000.txt first.")
    return common_words


def syllabify_word(word):
    """
    Simple syllabification of English words.

    This is a basic heuristic - not perfect, but good enough for training.

    Rules:
    - Vowel groups form syllable nuclei
    - Consonants between vowels split based on common patterns
    - Single consonant goes with following vowel
    - Double consonants split between syllables

    Args:
        word: English word

    Returns:
        list: Syllables (e.g., "computer" -> ["com", "pu", "ter"])
    """
    if len(word) <= 3:
        return [word]  # Short words are single syllable

    vowels = set('aeiouAEIOU')
    syllables = []
    current = ""

    for i, char in enumerate(word):
        current += char

        # Check if we should break here
        if i < len(word) - 1:
            # If current char is vowel and next is consonant, might break
            if char in vowels and word[i+1] not in vowels:
                # Look ahead for pattern
                if i < len(word) - 2 and word[i+2] in vowels:
                    # VCV pattern - break after consonant
                    current += word[i+1]
                    syllables.append(current)
                    current = ""
                    continue
                elif i < len(word) - 2 and word[i+1] == word[i+2]:
                    # Double consonant - break between them
                    syllables.append(current)
                    current = ""
                    continue

    # Add remaining
    if current:
        if syllables:
            # Merge short endings
            if len(current) <= 2:
                syllables[-1] += current
            else:
                syllables.append(current)
        else:
            syllables.append(current)

    return syllables if syllables else [word]


def annotate_word_with_syllables(word):
    """
    Create annotated word data with syllable boundaries.

    Args:
        word: English word

    Returns:
        dict: Annotated word data
    """
    syllables = syllabify_word(word)

    # Determine pattern (simplified)
    pattern_parts = []
    for syll in syllables:
        # Count vowels vs consonants
        vowel_count = sum(1 for c in syll if c in 'aeiouAEIOU')
        consonant_count = len(syll) - vowel_count

        if vowel_count == 1 and consonant_count == 0:
            pattern_parts.append('V')
        elif vowel_count == 1 and consonant_count == 1:
            pattern_parts.append('CV' if syll[0] not in 'aeiouAEIOU' else 'VC')
        elif vowel_count == 1 and consonant_count == 2:
            pattern_parts.append('CVC')
        else:
            pattern_parts.append('X')  # Complex

    return {
        'word': word,
        'syllables': syllables,
        'syllable_count': len(syllables),
        'pattern': '-'.join(pattern_parts),
        'chars': list(word)
    }


def generate_word_repetition_pattern(words, repetitions=10):
    """
    Generate pattern with words repeated for Hebbian learning.

    Args:
        words: List of words to repeat
        repetitions: How many times to repeat each

    Returns:
        str: Pattern with words repeated and spaced
    """
    random.shuffle(words)
    text = ""
    for word in words:
        text += (word + ' ') * repetitions
        if random.random() < 0.3:
            text += '\n'
    return text


def generate_syllable_marked_words(word_data_list, count=20):
    """
    Generate words with syllable boundaries marked.

    Format: "com-pu-ter" or "com pu ter"

    Args:
        word_data_list: List of annotated word dictionaries
        count: How many words to generate

    Returns:
        str: Text with syllable-marked words
    """
    text = ""
    sample_words = random.sample(word_data_list, min(count, len(word_data_list)))

    for word_data in sample_words:
        # Show word with syllable boundaries
        marked = '-'.join(word_data['syllables'])
        text += marked + ' '

        # Sometimes show the complete word after
        if random.random() < 0.5:
            text += word_data['word'] + ' '

        if random.random() < 0.2:
            text += '\n'

    return text


def generate_word_completion_task(word_data_list, count=10):
    """
    Generate word completion tasks.

    Format: "comp____" -> "computer"
    """
    text = ""
    sample_words = random.sample(word_data_list, min(count, len(word_data_list)))

    for word_data in sample_words:
        word = word_data['word']
        if len(word) > 3:
            # Mask part of the word
            mask_start = random.randint(1, len(word) - 2)
            mask_end = min(mask_start + random.randint(1, 3), len(word))

            masked = word[:mask_start] + '_' * (mask_end - mask_start) + word[mask_end:]
            text += f"{masked} {word} "

    return text


def build_phase3_iteration(word_data_list):
    """
    Build a single Phase 3 training example for Layer 2.

    Combines:
    1. Word repetition (Hebbian learning)
    2. Syllable-marked words (compositional awareness)
    3. Word completion tasks (prediction)
    4. Plain word sequences (natural context)

    Args:
        word_data_list: List of annotated word dictionaries

    Returns:
        str: Complete training text for one iteration
    """
    text = ""

    # 1. Word repetition (40% of content)
    sample_words = random.sample([w['word'] for w in word_data_list],
                                 min(100, len(word_data_list)))
    text += generate_word_repetition_pattern(sample_words, repetitions=8)
    text += '\n'

    # 2. Syllable-marked words (30% of content)
    text += generate_syllable_marked_words(word_data_list, count=50)
    text += '\n'

    # 3. Word completion tasks (10% of content)
    text += generate_word_completion_task(word_data_list, count=20)
    text += '\n'

    # 4. Natural word sequences (20% of content)
    # Random words in sequence (simulating natural text flow)
    for _ in range(100):
        word = random.choice(word_data_list)['word']
        text += word + ' '
        if random.random() < 0.1:
            text += '\n'

    return text


def main():
    print("="*80)
    print("Phase 3 Dataset Builder: 1,000 Common Words")
    print("="*80)

    # Load 1,000 common words
    words = load_1000_common_words()
    print(f"\nLoaded {len(words)} common words")
    print(f"Sample words: {', '.join(words[:20])}")

    # Annotate all words with syllable information
    print("\nAnnotating words with syllable boundaries...")
    word_data_list = []
    for word in words:
        word_data = annotate_word_with_syllables(word)
        word_data_list.append(word_data)

    # Show sample annotations
    print(f"\nSample annotations:")
    for wd in word_data_list[:10]:
        sylls = '-'.join(wd['syllables'])
        print(f"  {wd['word']:15s} -> {sylls:20s} ({wd['pattern']})")

    # Output directory
    output_dir = Path(__file__).parent / "phase3_words"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "curriculum.jsonl"

    # Also save word annotations for reference
    annotations_file = output_dir / "word_annotations.json"
    with open(annotations_file, 'w') as f:
        json.dump(word_data_list, f, indent=2)
    print(f"\nSaved word annotations to: {annotations_file}")

    # Generate 20,000 iterations (2,000 per cycle × 10 cycles)
    num_iterations = 20000

    print(f"\nGenerating {num_iterations:,} iterations...")
    print(f"Output: {output_file}")

    examples = []
    for i in range(num_iterations):
        text = build_phase3_iteration(word_data_list)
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
    print(f"Phase 3 Dataset Complete!")
    print(f"  Iterations: {len(examples):,}")
    print(f"  File size: {file_size / 1024 / 1024:.2f} MB")
    print(f"  Location: {output_file}")

    # Sample
    sample_text = examples[0]['text']
    print(f"\nSample (first 500 chars of iteration 1):")
    print(f"{sample_text[:500]}")
    print(f"...")
    print(f"\n(Total iteration length: {len(sample_text):,} chars)")

    # Word distribution analysis
    all_text = ''.join([ex['text'] for ex in examples[:100]])  # Sample first 100
    words_in_sample = all_text.split()
    word_counts = Counter(words_in_sample)
    top_15 = word_counts.most_common(15)
    print(f"\nTop 15 most common words in dataset:")
    for word, count in top_15:
        print(f"  {word}: {count:,}")

    print(f"\n{'='*80}")
    print("✓ Phase 3 word dataset ready for Layer 2 training")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
