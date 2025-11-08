#!/usr/bin/env python3
"""
Generate Phase 2 content: Alternating Language and Math every 100 iterations.

Phase 2: Iterations 0-7,499 (7,500 total)
- Language: 3,750 iterations (even hundreds: 0-99, 200-299, 400-499...)
- Math: 3,750 iterations (odd hundreds: 100-199, 300-399, 500-599...)

Each iteration: 1.2KB preamble + 14KB content = ~15.2KB total
"""

import json
import random
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
LANG_DIR = BASE_DIR / "phase2_language"
MATH_DIR = BASE_DIR / "phase2_math"
WIKTIONARY_CACHE = BASE_DIR / "wiktionary_cache.json"

# Create directories
LANG_DIR.mkdir(exist_ok=True)
MATH_DIR.mkdir(exist_ok=True)

def load_vocabulary():
    """Load vocabulary from cache (must be generated first)."""
    if not WIKTIONARY_CACHE.exists():
        print(f"ERROR: {WIKTIONARY_CACHE} not found!")
        print("Run generate_vocabulary_iterations.py first to extract Wiktionary.")
        return []

    with open(WIKTIONARY_CACHE, 'r', encoding='utf-8') as f:
        vocab = json.load(f)

    return list(vocab.values())

def format_vocabulary_entry(entry):
    """Format a vocabulary entry for training."""
    return f"{entry['word']} | {entry['syllabification']} | {entry['ipa']} | {entry['definition']} | {entry['example']}"

def generate_language_iteration(iteration, vocab_list, words_per_iter=80):
    """Generate language content for one iteration."""
    # Deterministic selection based on iteration
    start_idx = (iteration * words_per_iter) % len(vocab_list)

    selected = []
    for i in range(words_per_iter):
        idx = (start_idx + i) % len(vocab_list)
        selected.append(vocab_list[idx])

    lines = [format_vocabulary_entry(entry) for entry in selected]
    content = "\n".join(lines) + "\n"

    return content

def generate_math_iteration(math_iteration, math_type):
    """Generate math content for one iteration."""
    facts = []

    if math_type == "addition":
        # All combinations 0+0 to 12+12
        for a in range(13):
            for b in range(13):
                facts.append(f"{a}+{b}={a+b}")

    elif math_type == "subtraction":
        # All valid subtractions (non-negative)
        for a in range(13):
            for b in range(a + 1):
                facts.append(f"{a}-{b}={a-b}")

    elif math_type == "multiplication":
        # All combinations 0×0 to 12×12
        for a in range(13):
            for b in range(13):
                facts.append(f"{a}*{b}={a*b}")

    elif math_type == "division":
        # All valid divisions (no remainder)
        for quotient in range(13):
            for divisor in range(1, 13):
                dividend = quotient * divisor
                facts.append(f"{dividend}/{divisor}={quotient}")

    elif math_type == "mixed":
        # Generate mixed problems
        random.seed(42 + math_iteration)  # Reproducible per iteration
        ops = []
        for _ in range(1400):  # Fill ~14KB
            op_type = random.choice([
                lambda: f"{random.randint(0,12)}+{random.randint(0,12)}-{random.randint(0,6)}",
                lambda: f"{random.randint(0,12)}*{random.randint(0,6)}+{random.randint(0,12)}",
                lambda: f"({random.randint(0,12)}+{random.randint(0,12)})*{random.randint(0,6)}",
                lambda: f"{random.randint(0,12)}+{random.randint(0,12)}+{random.randint(0,12)}",
            ])
            expr = op_type()
            try:
                result = eval(expr)
                if 0 <= result <= 200:
                    ops.append(f"{expr}={result}")
            except:
                pass

        return "\n".join(ops) + "\n"

    # Cycle through facts to fill ~14KB (1400 facts)
    FACTS_PER_ITER = 1400
    content_lines = []
    for i in range(FACTS_PER_ITER):
        content_lines.append(facts[i % len(facts)])

    return "\n".join(content_lines) + "\n"

def main():
    print("=" * 70)
    print("Phase 2 Content Generation")
    print("=" * 70)
    print()
    print("Pattern: Alternating Language/Math every 100 iterations")
    print("  Iterations 0-99:     LANGUAGE")
    print("  Iterations 100-199:  MATH (addition)")
    print("  Iterations 200-299:  LANGUAGE")
    print("  Iterations 300-399:  MATH (subtraction)")
    print("  ... and so on")
    print()

    # Load vocabulary
    print("Loading vocabulary...")
    vocab = load_vocabulary()
    if not vocab:
        print("ERROR: No vocabulary available. Exiting.")
        return

    print(f"  ✓ Loaded {len(vocab):,} vocabulary entries")
    print()

    # Shuffle for variety
    random.seed(42)
    random.shuffle(vocab)

    # Math progression
    math_types = ["addition", "subtraction", "multiplication", "division", "mixed"]
    math_per_type = 750  # 750 iterations per math type

    lang_count = 0
    math_count = 0

    print("Generating iterations...")
    print("-" * 70)

    for iteration in range(7500):
        hundred_block = iteration // 100

        if hundred_block % 2 == 0:
            # LANGUAGE iteration
            content = generate_language_iteration(iteration, vocab, words_per_iter=80)
            filepath = LANG_DIR / f"iteration_{iteration:05d}.txt"
            filepath.write_text(content, encoding='utf-8')
            lang_count += 1

        else:
            # MATH iteration
            # Determine which math type based on math_count
            math_type_idx = math_count // math_per_type
            if math_type_idx >= len(math_types):
                math_type_idx = len(math_types) - 1  # Stay on mixed

            math_type = math_types[math_type_idx]

            content = generate_math_iteration(math_count, math_type)
            filepath = MATH_DIR / f"iteration_{iteration:05d}.txt"
            filepath.write_text(content, encoding='utf-8')
            math_count += 1

        if (iteration + 1) % 500 == 0:
            print(f"  Generated {iteration + 1:,} / 7,500 iterations...")

    print()
    print("=" * 70)
    print("✓ Phase 2 Generation Complete")
    print("=" * 70)
    print(f"  Language iterations: {lang_count:,}")
    print(f"  Math iterations: {math_count:,}")
    print(f"  Total: {lang_count + math_count:,}")
    print()

    # Sample files
    sample_lang = LANG_DIR / "iteration_00000.txt"
    sample_math = MATH_DIR / "iteration_00100.txt"

    if sample_lang.exists():
        size = sample_lang.stat().st_size
        print(f"  Sample language file: {size:,} bytes (~{size/1024:.1f}KB)")

    if sample_math.exists():
        size = sample_math.stat().st_size
        print(f"  Sample math file: {size:,} bytes (~{size/1024:.1f}KB)")

    print()
    print(f"  Files saved to:")
    print(f"    {LANG_DIR}/")
    print(f"    {MATH_DIR}/")

if __name__ == "__main__":
    main()
