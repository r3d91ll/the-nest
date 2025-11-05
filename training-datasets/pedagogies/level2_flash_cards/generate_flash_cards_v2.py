#!/usr/bin/env python3
"""
Generate Flash Cards Level 2 Pedagogy (v2 with Math + Symbols)

Creates interleaved training showing:
1. Level 0 symbol flash cards (EVERY iteration)
2. Syllable-to-word composition
3. Math in BOTH symbolic AND written forms

Format per iteration (~282 lines):
  + plus plus
  - mi nus minus
  × times times
  = e quals equals
  ... (33 symbol flash cards)
  how ev er however
  5 + 3 = 8
  five plus three equals eight
  lay er layer
  12 × 4 = 48
  twelve times four equals forty eight
  ...

Total: 33 symbols + 83 vocab + 83 math problems (2 lines each) = ~282 lines/iteration
"""

import json
import random
from pathlib import Path
from typing import List, Tuple

# Paths
VOCAB_FILE = Path(__file__).parent.parent.parent / 'vocabulary_50k.jsonl'
OUTPUT_DIR = Path(__file__).parent / 'data'
OUTPUT_FILE = OUTPUT_DIR / 'flash_cards_math_vocab.jsonl'

# Configuration
VOCAB_PER_ITERATION = 83
MATH_PER_ITERATION = 83  # Each = 2 lines (symbolic + written)
NUM_ITERATIONS = 200
RANDOM_SEED = 42

# Number word mappings (0-100)
ONES = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine']
TENS = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety']
TEENS = ['ten', 'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen',
         'sixteen', 'seventeen', 'eighteen', 'nineteen']

# Level 0 Symbol Flash Cards (symbol → syllabified word)
# These appear in EVERY iteration to reinforce symbol recognition
SYMBOL_FLASH_CARDS = [
    # Math operators
    ('+', 'plus', 'plus'),
    ('-', 'mi nus', 'minus'),
    ('×', 'times', 'times'),
    ('÷', 'di vide', 'divide'),
    ('=', 'e quals', 'equals'),
    ('<', 'less', 'less'),
    ('>', 'grea ter', 'greater'),
    ('%', 'per cent', 'percent'),

    # Punctuation
    ('.', 'pe ri od', 'period'),
    (',', 'com ma', 'comma'),
    ('!', 'ex cla ma tion', 'exclamation'),
    ('?', 'ques tion', 'question'),
    (':', 'co lon', 'colon'),
    (';', 'se mi co lon', 'semicolon'),
    ("'", 'a pos tro phe', 'apostrophe'),
    ('"', 'quo ta tion', 'quotation'),

    # Brackets
    ('(', 'pa ren', 'paren'),
    (')', 'pa ren', 'paren'),
    ('[', 'brack et', 'bracket'),
    (']', 'brack et', 'bracket'),
    ('{', 'brace', 'brace'),
    ('}', 'brace', 'brace'),

    # Special characters
    ('@', 'at', 'at'),
    ('#', 'hash', 'hash'),
    ('$', 'dol lar', 'dollar'),
    ('&', 'am per sand', 'ampersand'),
    ('*', 'as ter isk', 'asterisk'),
    ('/', 'slash', 'slash'),
    ('\\', 'back slash', 'backslash'),
    ('|', 'pipe', 'pipe'),
    ('_', 'un der score', 'underscore'),
    ('~', 'til de', 'tilde'),
    ('`', 'back tick', 'backtick'),
]


def number_to_word(n: int) -> str:
    """
    Convert number (0-999) to written English.

    Examples:
        5 → "five"
        12 → "twelve"
        48 → "forty eight"
        100 → "one hundred"
    """
    if n < 10:
        return ONES[n]
    elif n < 20:
        return TEENS[n - 10]
    elif n < 100:
        tens_digit = n // 10
        ones_digit = n % 10
        if ones_digit == 0:
            return TENS[tens_digit]
        else:
            return f"{TENS[tens_digit]} {ONES[ones_digit]}"
    elif n < 1000:
        hundreds_digit = n // 100
        remainder = n % 100
        result = f"{ONES[hundreds_digit]} hundred"
        if remainder > 0:
            result += f" {number_to_word(remainder)}"
        return result
    else:
        return str(n)  # Fallback for large numbers


def syllabify_word(word: str) -> str:
    """Simple syllabification using basic English rules."""
    word = word.lower()
    vowels = set('aeiouy')

    if len(word) <= 3:
        return word

    syllables = []
    current = []
    i = 0

    while i < len(word):
        char = word[i]
        current.append(char)

        if i < len(word) - 2:
            curr_char = word[i]
            next_char = word[i + 1]
            next_next_char = word[i + 2]

            # -le ending
            if i >= 1 and next_char == 'l' and next_next_char == 'e':
                if i < len(word) - 2:
                    syllables.append(''.join(current[:-1]))
                    current = [curr_char]
                i += 1
                continue

            # Double consonants
            if (curr_char == next_char and
                curr_char not in vowels and
                i > 0 and word[i-1] in vowels):
                syllables.append(''.join(current[:-1]))
                current = [curr_char]
                i += 1
                continue

            # Consonant + vowel
            if (curr_char in vowels and
                next_char not in vowels and
                next_next_char in vowels):
                syllables.append(''.join(current))
                current = []
                i += 1
                continue

        i += 1

    if current:
        syllables.append(''.join(current))

    # Clean up single-letter syllables at start
    if len(syllables) > 1 and len(syllables[0]) == 1 and syllables[0] in vowels:
        syllables[0] = syllables[0] + syllables[1]
        syllables = [syllables[0]] + syllables[2:]

    return ' '.join(syllables) if syllables else word


def generate_math_problem() -> Tuple[str, str]:
    """
    Generate a math problem in both symbolic and written forms.

    Returns:
        (symbolic_form, written_form)
        e.g., ("5 + 3 = 8", "five plus three equals eight")
    """
    # Choose operation type
    op_type = random.choice(['add', 'subtract', 'multiply'])

    if op_type == 'add':
        a = random.randint(0, 20)
        b = random.randint(0, 20)
        result = a + b
        symbolic = f"{a} + {b} = {result}"
        written = f"{number_to_word(a)} plus {number_to_word(b)} equals {number_to_word(result)}"

    elif op_type == 'subtract':
        a = random.randint(0, 20)
        b = random.randint(0, min(a, 20))  # Ensure non-negative result
        result = a - b
        symbolic = f"{a} - {b} = {result}"
        written = f"{number_to_word(a)} minus {number_to_word(b)} equals {number_to_word(result)}"

    else:  # multiply
        a = random.randint(1, 20)
        b = random.randint(1, 20)
        result = a * b
        symbolic = f"{a} × {b} = {result}"
        written = f"{number_to_word(a)} times {number_to_word(b)} equals {number_to_word(result)}"

    return symbolic, written


def ensure_multiplication_coverage() -> List[Tuple[str, str]]:
    """
    Generate ALL multiplication tables 1-20.

    Returns:
        List of (symbolic, written) tuples for 1×1 through 20×20 (400 problems)
    """
    problems = []
    for a in range(1, 21):
        for b in range(1, 21):
            result = a * b
            symbolic = f"{a} × {b} = {result}"
            written = f"{number_to_word(a)} times {number_to_word(b)} equals {number_to_word(result)}"
            problems.append((symbolic, written))
    return problems


def load_vocabulary(vocab_file: Path) -> List[str]:
    """Load vocabulary from JSONL file."""
    words = []
    with open(vocab_file, 'r') as f:
        for line in f:
            entry = json.loads(line)
            word = entry['output']
            if len(word) <= 15 and word.isalpha():
                words.append(word)
    return words


def generate_flash_card_line(word: str) -> str:
    """Generate flash card: 'syllables word'"""
    syllables = syllabify_word(word)
    return f"{syllables} {word}"


def generate_iteration(words: List[str],
                       mult_table: List[Tuple[str, str]],
                       vocab_count: int,
                       math_count: int) -> str:
    """
    Generate single training iteration with symbol flash cards + alternating vocab/math.

    Args:
        words: Full vocabulary list
        mult_table: Complete multiplication table
        vocab_count: Number of vocab words for this iteration
        math_count: Number of math problems for this iteration

    Returns:
        Iteration text with symbol flash cards followed by alternating vocab and math
    """
    lines = []

    # 1. ALWAYS include Level 0 symbol flash cards (every iteration)
    for symbol, syllables, word in SYMBOL_FLASH_CARDS:
        lines.append(f"{symbol} {syllables} {word}")

    # 2. Sample vocab and math
    vocab_samples = random.sample(words, min(vocab_count, len(words)))

    # Sample math (ensure some from multiplication table)
    mult_samples = random.sample(mult_table, min(math_count // 2, len(mult_table)))
    other_math = [generate_math_problem() for _ in range(math_count - len(mult_samples))]
    math_samples = mult_samples + other_math
    random.shuffle(math_samples)

    # 3. Interleave vocab and math
    for i in range(max(vocab_count, math_count)):
        if i < vocab_count:
            lines.append(generate_flash_card_line(vocab_samples[i]))
        if i < math_count:
            symbolic, written = math_samples[i]
            lines.append(symbolic)
            lines.append(written)

    return '\n'.join(lines)


def main():
    """Generate flash cards pedagogy with symbols, vocab, and math."""
    print("=" * 70)
    print("Flash Cards Level 2 Pedagogy Generator (v2 with Math + Symbols)")
    print("=" * 70)
    print()

    # Symbol flash cards
    print(f"Level 0 Symbol Flash Cards (included in EVERY iteration):")
    print(f"  Total symbols: {len(SYMBOL_FLASH_CARDS)}")
    print(f"  Sample symbols:")
    for symbol, syllables, word in SYMBOL_FLASH_CARDS[:10]:
        print(f"    {symbol} {syllables} {word}")
    print(f"    ... ({len(SYMBOL_FLASH_CARDS) - 10} more symbols)")
    print()

    # Load vocabulary
    print(f"Loading vocabulary from: {VOCAB_FILE}")
    words = load_vocabulary(VOCAB_FILE)
    print(f"  ✓ Loaded {len(words):,} words")
    print()

    # Generate multiplication table
    print("Generating complete multiplication table (1-20)...")
    mult_table = ensure_multiplication_coverage()
    print(f"  ✓ Generated {len(mult_table):,} multiplication problems")
    print()

    # Test conversions
    print("Testing number-to-word conversions:")
    test_numbers = [0, 5, 12, 18, 20, 48, 81, 100, 144, 400]
    for num in test_numbers:
        print(f"  {num:3d} → {number_to_word(num)}")
    print()

    # Test math generation
    print("Testing math problem generation:")
    for _ in range(5):
        symbolic, written = generate_math_problem()
        print(f"  {symbolic}")
        print(f"  {written}")
        print()

    # Generate iterations
    random.seed(RANDOM_SEED)
    print(f"Generating {NUM_ITERATIONS} iterations...")
    print(f"  Symbol flash cards: {len(SYMBOL_FLASH_CARDS)} (every iteration)")
    print(f"  Vocab per iteration: {VOCAB_PER_ITERATION}")
    print(f"  Math per iteration: {MATH_PER_ITERATION} (×2 lines)")
    total_lines = len(SYMBOL_FLASH_CARDS) + VOCAB_PER_ITERATION + MATH_PER_ITERATION * 2
    print(f"  Total lines per iteration: ~{total_lines}")
    print()

    iterations = []
    for i in range(NUM_ITERATIONS):
        iteration_text = generate_iteration(words, mult_table, VOCAB_PER_ITERATION, MATH_PER_ITERATION)
        iterations.append(iteration_text)

    print(f"  ✓ Generated {len(iterations):,} iterations")
    print()

    # Write to JSONL
    print(f"Writing to: {OUTPUT_FILE}")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_FILE, 'w') as f:
        for iteration_text in iterations:
            entry = {'text': iteration_text}
            f.write(json.dumps(entry) + '\n')

    file_size_kb = OUTPUT_FILE.stat().st_size / 1024
    print(f"  ✓ Wrote {len(iterations):,} iterations ({file_size_kb:.1f} KB)")
    print()

    # Sample output
    print("Sample iteration (first 40 lines):")
    first_iteration = json.loads(open(OUTPUT_FILE).readline())
    all_lines = first_iteration['text'].split('\n')
    first_lines = all_lines[:40]
    for i, line in enumerate(first_lines, 1):
        print(f"  {i:2d}. {line}")
    remaining = len(all_lines) - 40
    print(f"  ... ({remaining} more lines)")
    print()

    print("=" * 70)
    print("✓ Flash Cards Level 2 Pedagogy Generated Successfully!")
    print("=" * 70)
    print()
    print("Summary:")
    print(f"  Output file: {OUTPUT_FILE}")
    print(f"  Total iterations: {len(iterations):,}")
    print(f"  Symbol flash cards: {len(SYMBOL_FLASH_CARDS)} (every iteration)")
    print(f"  Vocab per iteration: {VOCAB_PER_ITERATION}")
    print(f"  Math per iteration: {MATH_PER_ITERATION} (×2 lines = {MATH_PER_ITERATION*2} total)")
    total_lines = len(SYMBOL_FLASH_CARDS) + VOCAB_PER_ITERATION + MATH_PER_ITERATION * 2
    print(f"  Lines per iteration: ~{total_lines}")
    print(f"  File size: {file_size_kb:.1f} KB")
    print()
    print("Pedagogy teaches:")
    print("  • Level 0 symbol recognition (reinforced every iteration)")
    print("  • Syllable-to-word composition")
    print("  • Math in symbolic form (Level 0 primitives)")
    print("  • Math in written form (Level 2/3 words)")
    print("  • Cross-abstraction layer learning (bidirectional)")


if __name__ == "__main__":
    main()
