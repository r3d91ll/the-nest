#!/usr/bin/env python3
"""
Phase 2 Dataset Builder: Syllable Patterns

Generates training data for Layer 1 (syllable composition from character primitives).

Purpose:
- Train Layer 1 to recognize common English syllable patterns
- Learn composition: characters → syllables
- Prepare for word formation in Layer 2

Common English syllable patterns:
- CV (consonant-vowel): "ba", "te", "mo"
- CVC (consonant-vowel-consonant): "bat", "ten", "mop"
- VC (vowel-consonant): "at", "in", "up"
- V (vowel alone): "a", "I"
- VCC: "and", "old"
- CCV: "bla", "str"

Output: phase2_syllables/curriculum.jsonl
Iterations: 3,000 per cycle × 10 cycles = 30,000 total Phase 2 iterations
"""

import json
import random
from pathlib import Path
from collections import Counter


def get_consonants_and_vowels():
    """Get English consonants and vowels."""
    vowels = list('aeiou')
    consonants = list('bcdfghjklmnpqrstvwxyz')
    return consonants, vowels


def generate_cv_syllable():
    """Generate consonant-vowel syllable (e.g., 'ba', 'te')."""
    consonants, vowels = get_consonants_and_vowels()
    return random.choice(consonants) + random.choice(vowels)


def generate_cvc_syllable():
    """Generate consonant-vowel-consonant syllable (e.g., 'bat', 'ten')."""
    consonants, vowels = get_consonants_and_vowels()
    return random.choice(consonants) + random.choice(vowels) + random.choice(consonants)


def generate_vc_syllable():
    """Generate vowel-consonant syllable (e.g., 'at', 'in')."""
    consonants, vowels = get_consonants_and_vowels()
    return random.choice(vowels) + random.choice(consonants)


def generate_v_syllable():
    """Generate single vowel syllable."""
    vowels = list('aeiou')
    return random.choice(vowels)


def generate_vcc_syllable():
    """Generate vowel-consonant-consonant syllable (e.g., 'and', 'old')."""
    consonants, vowels = get_consonants_and_vowels()
    return random.choice(vowels) + random.choice(consonants) + random.choice(consonants)


def generate_ccv_syllable():
    """Generate consonant-consonant-vowel syllable (e.g., 'bla', 'str')."""
    consonants, vowels = get_consonants_and_vowels()
    # Use common consonant clusters
    clusters = ['bl', 'br', 'cl', 'cr', 'dr', 'fl', 'fr', 'gl', 'gr', 'pl', 'pr',
                'sc', 'sk', 'sl', 'sm', 'sn', 'sp', 'st', 'sw', 'tr', 'tw', 'qu']
    cluster = random.choice(clusters)
    return cluster + random.choice(vowels)


def get_common_english_syllables():
    """
    Get list of actual common English syllables.

    These are real syllables from frequent English words.
    """
    common_syllables = [
        # Single letter
        'a', 'I',
        # Two-letter
        'ab', 'ad', 'am', 'an', 'as', 'at', 'be', 'by', 'do', 'go', 'he',
        'if', 'in', 'is', 'it', 'me', 'my', 'no', 'of', 'on', 'or', 'so',
        'to', 'up', 'us', 'we',
        # Three-letter
        'and', 'are', 'but', 'can', 'for', 'had', 'has', 'her', 'his', 'not',
        'one', 'our', 'out', 'the', 'was', 'who', 'you',
        # Common syllables from longer words
        'tion', 'ing', 'ness', 'ment', 'able', 'ful', 'less', 'ly', 'er', 'est',
        'com', 'con', 'dis', 'pre', 'pro', 're', 'un', 'en', 'ex', 'de',
        # More patterns
        'al', 'ar', 'ed', 'en', 'er', 'es', 'le', 'ly', 'ry', 'ty',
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
    return common_syllables


def generate_syllable_repetition_pattern(syllables, repetitions=20):
    """
    Generate pattern with syllables repeated for Hebbian learning.

    Args:
        syllables: List of syllables to repeat
        repetitions: How many times to repeat each

    Returns:
        str: Pattern with syllables repeated and spaced
    """
    random.shuffle(syllables)
    text = ""
    for syll in syllables:
        text += (syll + ' ') * repetitions
        text += '\n'
    return text


def generate_syllable_pattern_sequence():
    """
    Generate sequence showing syllable pattern types.

    Example: "ba te mi (CV) | bat ten mop (CVC) | at in up (VC)"
    """
    text = ""

    # CV patterns
    cv_syllables = [generate_cv_syllable() for _ in range(10)]
    text += ' '.join(cv_syllables) + ' '

    # CVC patterns
    cvc_syllables = [generate_cvc_syllable() for _ in range(10)]
    text += ' '.join(cvc_syllables) + ' '

    # VC patterns
    vc_syllables = [generate_vc_syllable() for _ in range(10)]
    text += ' '.join(vc_syllables) + ' '

    # VCC patterns
    vcc_syllables = [generate_vcc_syllable() for _ in range(5)]
    text += ' '.join(vcc_syllables) + ' '

    # CCVpatterns
    ccv_syllables = [generate_ccv_syllable() for _ in range(5)]
    text += ' '.join(ccv_syllables) + ' '

    return text


def build_phase2_iteration():
    """
    Build a single Phase 2 training example for Layer 1.

    Combines:
    1. Common English syllables (real patterns)
    2. Generated syllable patterns (CV, CVC, VC, etc.)
    3. Repetition for Hebbian learning

    Returns:
        str: Complete training text for one iteration
    """
    common_syllables = get_common_english_syllables()

    text = ""

    # 1. Common syllable repetition (40% of content)
    sample_syllables = random.sample(common_syllables, min(50, len(common_syllables)))
    text += generate_syllable_repetition_pattern(sample_syllables, repetitions=15)

    # 2. Syllable pattern sequences (30% of content)
    for _ in range(5):
        text += generate_syllable_pattern_sequence()
        text += '\n'

    # 3. Mixed syllable practice (30% of content)
    # Random syllables spaced for pattern recognition
    for _ in range(100):
        pattern_type = random.choice(['cv', 'cvc', 'vc', 'v', 'vcc', 'ccv', 'common'])

        if pattern_type == 'cv':
            text += generate_cv_syllable() + ' '
        elif pattern_type == 'cvc':
            text += generate_cvc_syllable() + ' '
        elif pattern_type == 'vc':
            text += generate_vc_syllable() + ' '
        elif pattern_type == 'v':
            text += generate_v_syllable() + ' '
        elif pattern_type == 'vcc':
            text += generate_vcc_syllable() + ' '
        elif pattern_type == 'ccv':
            text += generate_ccv_syllable() + ' '
        else:  # common
            text += random.choice(common_syllables) + ' '

        if random.random() < 0.1:
            text += '\n'

    return text


def main():
    print("="*80)
    print("Phase 2 Dataset Builder: Syllable Patterns")
    print("="*80)

    common_syllables = get_common_english_syllables()
    print(f"\nCommon English syllables: {len(common_syllables)}")
    print(f"Sample syllables: {', '.join(common_syllables[:20])}")

    # Output directory
    output_dir = Path(__file__).parent / "phase2_syllables"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_file = output_dir / "curriculum.jsonl"

    # Generate 30,000 iterations (3,000 per cycle × 10 cycles)
    num_iterations = 30000

    print(f"\nGenerating {num_iterations:,} iterations...")
    print(f"Output: {output_file}")

    examples = []
    for i in range(num_iterations):
        text = build_phase2_iteration()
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
    print(f"Phase 2 Dataset Complete!")
    print(f"  Iterations: {len(examples):,}")
    print(f"  File size: {file_size / 1024 / 1024:.2f} MB")
    print(f"  Location: {output_file}")

    # Sample
    sample_text = examples[0]['text']
    print(f"\nSample (first 500 chars of iteration 1):")
    print(f"{sample_text[:500]}")
    print(f"...")
    print(f"\n(Total iteration length: {len(sample_text):,} chars)")

    # Syllable distribution analysis
    all_text = ''.join([ex['text'] for ex in examples[:100]])  # Sample first 100
    syllables_in_sample = all_text.split()
    syll_counts = Counter(syllables_in_sample)
    top_15 = syll_counts.most_common(15)
    print(f"\nTop 15 most common syllables in dataset:")
    for syll, count in top_15:
        print(f"  {syll}: {count:,}")

    print(f"\n{'='*80}")
    print("✓ Phase 2 syllable dataset ready for Layer 1 training")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
