"""
Generate Simple Arithmetic Dataset

Creates 10,000 arithmetic expressions: <operand1> <op> <operand2> = <result>

Test: Does pure arithmetic activate Layer 0 (foundational primitives)?
"""

import random
from pathlib import Path

# Configuration
OUTPUT_DIR = Path("training-datasets/math-primitives/arithmetic")
OUTPUT_FILE = OUTPUT_DIR / "simple.txt"
NUM_EXAMPLES = 10000
RANGE_MIN = 0
RANGE_MAX = 100

OPERATIONS = [
    ('+', lambda a, b: a + b),
    ('-', lambda a, b: a - b if a >= b else b - a),  # Ensure non-negative
    ('*', lambda a, b: a * b),
    ('/', lambda a, b: a // b if b != 0 else 0),  # Integer division, handle div by zero
]

def generate_expression():
    """Generate single arithmetic expression"""
    a = random.randint(RANGE_MIN, RANGE_MAX)
    b = random.randint(RANGE_MIN, RANGE_MAX)

    op_symbol, op_func = random.choice(OPERATIONS)

    # Special handling for subtraction and division
    if op_symbol == '-':
        # Ensure result is non-negative
        if a < b:
            a, b = b, a
    elif op_symbol == '/':
        # Avoid division by zero and ensure clean division
        if b == 0:
            b = 1
        # For cleaner results, make a a multiple of b sometimes
        if random.random() < 0.5:
            a = b * random.randint(1, 10)

    result = op_func(a, b)

    return f"{a} {op_symbol} {b} = {result}"

def main():
    print("="*80)
    print("Generating Simple Arithmetic Dataset")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Examples: {NUM_EXAMPLES:,}")
    print(f"  Range: {RANGE_MIN}-{RANGE_MAX}")
    print(f"  Operations: +, -, *, /")
    print(f"  Output: {OUTPUT_FILE}")

    # Generate examples
    print(f"\nGenerating {NUM_EXAMPLES:,} arithmetic expressions...")

    expressions = []
    for i in range(NUM_EXAMPLES):
        expr = generate_expression()
        expressions.append(expr)

        if (i + 1) % 1000 == 0:
            print(f"  Generated {i+1:,}/{NUM_EXAMPLES:,} ({(i+1)/NUM_EXAMPLES*100:.1f}%)")

    # Add newlines between expressions for readability
    text = '\n'.join(expressions)

    # Write to file
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, 'w') as f:
        f.write(text)

    # Statistics
    file_size = len(text.encode('utf-8'))
    print(f"\n✓ Dataset generated successfully!")
    print(f"  File: {OUTPUT_FILE}")
    print(f"  Size: {file_size:,} bytes ({file_size/1024:.1f} KB)")
    print(f"  Examples: {len(expressions):,}")
    print(f"  Avg length: {len(text)/len(expressions):.1f} chars/example")

    # Show samples
    print(f"\nSample expressions:")
    for i in range(10):
        print(f"  {expressions[i]}")

    # Distribution check
    ops_count = {'+': 0, '-': 0, '*': 0, '/': 0}
    for expr in expressions:
        for op in ops_count.keys():
            if f' {op} ' in expr:
                ops_count[op] += 1
                break

    print(f"\nOperation distribution:")
    for op, count in ops_count.items():
        print(f"  {op}: {count:,} ({count/len(expressions)*100:.1f}%)")

    print(f"\n" + "="*80)
    print("Next Steps:")
    print("="*80)
    print("  1. Train BDH on simple arithmetic:")
    print(f"     python train_math_primitive.py --dataset arithmetic_simple")
    print("  2. Analyze layer activation patterns:")
    print(f"     python analyze_math_primitive_layers.py --results-dir results_arithmetic_simple")
    print("  3. Compare to GSM8K:")
    print(f"     If Layer 0 > GSM8K → Arithmetic is more fundamental")
    print(f"     If Layer 0 ≈ GSM8K → GSM8K is pure arithmetic")
    print(f"     If Layer 0 < GSM8K → GSM8K has additional complexity")

if __name__ == '__main__':
    main()
