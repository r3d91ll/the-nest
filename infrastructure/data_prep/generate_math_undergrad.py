"""
Generate Undergraduate Math Dataset

Creates 10,000 undergraduate-level math problems covering:
- Calculus (derivatives, integrals)
- Linear algebra (matrices, vectors)
- Statistics (mean, variance, probability)
- Trigonometry (values, identities)
- Logarithms and exponentials

Test: Does higher mathematical abstraction shift activation to Layer 2-3?
"""

import random
import math
from pathlib import Path

# Configuration
OUTPUT_DIR = Path("training-datasets/math-primitives/undergrad")
OUTPUT_FILE = OUTPUT_DIR / "problems.txt"
NUM_EXAMPLES = 10000

def generate_derivative():
    """Generate simple derivative problems"""
    examples = [
        # Power rule
        lambda: f"d/dx[x^{n}] = {n}x^{n-1}" for n in range(2, 10)
    ]

    problems = []
    # Power rule
    for n in range(2, 8):
        problems.append(f"d/dx[x^{n}] = {n}x^{n-1}")

    # Polynomial derivatives
    for _ in range(5):
        a = random.randint(1, 10)
        n = random.randint(2, 5)
        problems.append(f"d/dx[{a}x^{n}] = {a*n}x^{n-1}")

    # Constants
    c = random.randint(1, 20)
    problems.append(f"d/dx[{c}] = 0")

    return random.choice(problems)

def generate_integral():
    """Generate simple integral problems"""
    problems = []

    # Power rule for integrals
    for n in range(1, 6):
        problems.append(f"∫x^{n} dx = x^{n+1}/{n+1} + C")

    # Simple polynomials
    for _ in range(3):
        a = random.randint(2, 10)
        n = random.randint(1, 4)
        problems.append(f"∫{a}x^{n} dx = {a}x^{n+1}/{n+1} + C")

    return random.choice(problems)

def generate_matrix():
    """Generate matrix operation problems"""
    # 2x2 matrix addition
    a11, a12 = random.randint(1, 10), random.randint(1, 10)
    a21, a22 = random.randint(1, 10), random.randint(1, 10)
    b11, b12 = random.randint(1, 10), random.randint(1, 10)
    b21, b22 = random.randint(1, 10), random.randint(1, 10)

    operations = [
        # Matrix addition
        f"[[{a11},{a12}],[{a21},{a22}]] + [[{b11},{b12}],[{b21},{b22}]] = [[{a11+b11},{a12+b12}],[{a21+b21},{a22+b22}]]",
        # Scalar multiplication
        f"{random.randint(2,5)} * [[{a11},{a12}],[{a21},{a22}]] = [[{2*a11},{2*a12}],[{2*a21},{2*a22}]]",
        # Determinant
        f"det([[{a11},{a12}],[{a21},{a22}]]) = {a11*a22 - a12*a21}",
    ]

    return random.choice(operations)

def generate_statistics():
    """Generate statistics problems"""
    # Mean
    nums = [random.randint(1, 20) for _ in range(random.randint(3, 6))]
    mean = sum(nums) / len(nums)

    # Variance (simplified)
    variance = sum((x - mean)**2 for x in nums) / len(nums)

    problems = [
        f"mean([{','.join(map(str, nums))}]) = {mean:.2f}",
        f"variance([{','.join(map(str, nums[:4]))}]) = {sum((x - sum(nums[:4])/4)**2 for x in nums[:4])/4:.2f}",
    ]

    return random.choice(problems)

def generate_trigonometry():
    """Generate trigonometry problems"""
    angles = [0, 30, 45, 60, 90, 180, 270, 360]
    angle = random.choice(angles)

    # Common trig values
    trig_values = {
        0: {'sin': 0, 'cos': 1, 'tan': 0},
        30: {'sin': 0.5, 'cos': 0.866, 'tan': 0.577},
        45: {'sin': 0.707, 'cos': 0.707, 'tan': 1},
        60: {'sin': 0.866, 'cos': 0.5, 'tan': 1.732},
        90: {'sin': 1, 'cos': 0, 'tan': 'undefined'},
        180: {'sin': 0, 'cos': -1, 'tan': 0},
        270: {'sin': -1, 'cos': 0, 'tan': 'undefined'},
        360: {'sin': 0, 'cos': 1, 'tan': 0},
    }

    if angle in [90, 270]:
        func = random.choice(['sin', 'cos'])
    else:
        func = random.choice(['sin', 'cos', 'tan'])

    value = trig_values[angle][func]
    return f"{func}({angle}°) = {value}"

def generate_logarithm():
    """Generate logarithm problems"""
    bases = [2, 10, 'e']
    base = random.choice(bases)

    if base == 'e':
        problems = [
            f"ln(e) = 1",
            f"ln(1) = 0",
            f"ln(e^{random.randint(2,5)}) = {random.randint(2,5)}",
        ]
    else:
        x = base ** random.randint(2, 4)
        result = math.log(x, base)
        problems = [
            f"log_{base}({x}) = {int(result)}",
            f"log_{base}(1) = 0",
            f"log_{base}({base}) = 1",
        ]

    return random.choice(problems)

def generate_exponential():
    """Generate exponential problems"""
    base = random.choice([2, 'e', 10])
    n = random.randint(0, 5)

    if base == 'e':
        if n == 0:
            return f"e^0 = 1"
        else:
            return f"e^{n} = {math.e**n:.3f}"
    else:
        return f"{base}^{n} = {base**n}"

def generate_vector():
    """Generate vector operation problems"""
    # Dot product
    v1 = [random.randint(1, 10) for _ in range(3)]
    v2 = [random.randint(1, 10) for _ in range(3)]
    dot = sum(a*b for a, b in zip(v1, v2))

    # Magnitude
    mag = math.sqrt(sum(x**2 for x in v1))

    problems = [
        f"[{','.join(map(str, v1))}] · [{','.join(map(str, v2))}] = {dot}",
        f"||[{','.join(map(str, v1))}]|| = {mag:.3f}",
    ]

    return random.choice(problems)

def main():
    print("="*80)
    print("Generating Undergraduate Math Dataset")
    print("="*80)
    print(f"\nConfiguration:")
    print(f"  Examples: {NUM_EXAMPLES:,}")
    print(f"  Topics: Calculus, Linear Algebra, Statistics, Trig, Logs")
    print(f"  Output: {OUTPUT_FILE}")

    # Problem generators with weights
    generators = [
        (generate_derivative, 15),      # Calculus - derivatives
        (generate_integral, 15),        # Calculus - integrals
        (generate_matrix, 15),          # Linear algebra
        (generate_statistics, 10),      # Statistics
        (generate_trigonometry, 15),    # Trigonometry
        (generate_logarithm, 10),       # Logarithms
        (generate_exponential, 10),     # Exponentials
        (generate_vector, 10),          # Vectors
    ]

    # Create weighted list
    weighted_generators = []
    for gen, weight in generators:
        weighted_generators.extend([gen] * weight)

    print(f"\nGenerating {NUM_EXAMPLES:,} problems...")

    problems = []
    topic_counts = {gen.__name__: 0 for gen, _ in generators}

    for i in range(NUM_EXAMPLES):
        gen = random.choice(weighted_generators)
        try:
            problem = gen()
            problems.append(problem)
            topic_counts[gen.__name__] += 1
        except Exception as e:
            print(f"Error generating problem: {e}")
            continue

        if (i + 1) % 1000 == 0:
            print(f"  Generated {i+1:,}/{NUM_EXAMPLES:,} ({(i+1)/NUM_EXAMPLES*100:.1f}%)")

    # Write to file
    text = '\n'.join(problems)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_FILE, 'w') as f:
        f.write(text)

    # Statistics
    file_size = len(text.encode('utf-8'))
    print(f"\n✓ Dataset generated successfully!")
    print(f"  File: {OUTPUT_FILE}")
    print(f"  Size: {file_size:,} bytes ({file_size/1024:.1f} KB)")
    print(f"  Examples: {len(problems):,}")
    print(f"  Avg length: {len(text)/len(problems):.1f} chars/example")

    # Show samples
    print(f"\nSample problems:")
    for i in range(15):
        print(f"  {problems[i]}")

    # Topic distribution
    print(f"\nTopic distribution:")
    for topic, count in sorted(topic_counts.items(), key=lambda x: -x[1]):
        print(f"  {topic}: {count:,} ({count/len(problems)*100:.1f}%)")

    print(f"\n" + "="*80)
    print("Next Steps:")
    print("="*80)
    print("  1. Train BDH on undergraduate math:")
    print(f"     python experiments/math_undergrad/code/train_undergrad.py")
    print("  2. Analyze layer activation patterns:")
    print(f"     python experiments/math_undergrad/code/analyze_undergrad_layers.py")
    print("  3. Compare to simple arithmetic:")
    print(f"     Expected: Layer 2-3 if complexity matters")
    print(f"     Or: Still Layer 0 if math primitives dominate")

if __name__ == '__main__':
    main()
