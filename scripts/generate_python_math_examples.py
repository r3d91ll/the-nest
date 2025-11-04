#!/usr/bin/env python3
"""
Generate Python + Math Training Dataset

Creates Python code examples demonstrating mathematical concepts for Levels 2-5:
- Level 2: Pre-algebra (variables, expressions, simple functions)
- Level 3: Algebra (equations, transformations)
- Level 4: Pre-calculus (trig, exponentials, sequences)
- Level 5: Calculus & Statistics (derivatives, integrals, stats)

Output: /home/todd/olympus/models/BDH/training-datasets/python_examples/

Created: 2025-11-02
"""

import json
import random
from pathlib import Path
from typing import List, Dict

# Paths
BDH_ROOT = Path(__file__).parent.parent
OUTPUT_DIR = BDH_ROOT / "training-datasets" / "python_examples"


def generate_level2_examples(num_samples: int = 5000) -> List[Dict]:
    """
    Generate Level 2: Pre-algebra with Python.

    Topics:
    - Variables and expressions
    - Simple functions
    - Basic algebra concepts in code

    Args:
        num_samples: Number of examples to generate

    Returns:
        List of example dictionaries
    """
    examples = []
    templates = [
        # Variables
        {
            'concept': 'variables',
            'code': '''# Assign values to variables
x = {x}
y = {y}
result = x + y
print(f"{{x}} + {{y}} = {{result}}")  # Output: {result}''',
            'explanation': 'Variables store values that can be used in calculations'
        },
        # Expressions
        {
            'concept': 'expressions',
            'code': '''# Evaluate mathematical expressions
expression = {a} * x + {b}
x = {x}
value = {a} * x + {b}
print(f"When x = {{x}}, {a}x + {b} = {{value}}")  # Output: {result}''',
            'explanation': 'Expressions combine variables and operations'
        },
        # Functions
        {
            'concept': 'functions',
            'code': '''# Define a function for area of rectangle
def rectangle_area(length, width):
    return length * width

area = rectangle_area({l}, {w})
print(f"Area: {{area}} square units")  # Output: {result}''',
            'explanation': 'Functions encapsulate reusable calculations'
        },
        # Linear relationships
        {
            'concept': 'linear',
            'code': '''# Linear relationship: y = mx + b
m = {m}
b = {b}
x = {x}
y = m * x + b
print(f"y = {{m}}x + {{b}} when x = {{x}}: y = {{y}}")  # Output: {result}''',
            'explanation': 'Linear equations describe straight-line relationships'
        },
    ]

    for _ in range(num_samples):
        template = random.choice(templates)

        if template['concept'] == 'variables':
            x, y = random.randint(1, 50), random.randint(1, 50)
            result = x + y
            code = template['code'].format(x=x, y=y, result=result)
        elif template['concept'] == 'expressions':
            a, b, x = random.randint(2, 10), random.randint(1, 20), random.randint(1, 10)
            result = a * x + b
            code = template['code'].format(a=a, b=b, x=x, result=result)
        elif template['concept'] == 'functions':
            l, w = random.randint(5, 20), random.randint(5, 20)
            result = l * w
            code = template['code'].format(l=l, w=w, result=result)
        else:  # linear
            m, b, x = random.randint(1, 5), random.randint(1, 10), random.randint(1, 10)
            result = m * x + b
            code = template['code'].format(m=m, b=b, x=x, result=result)

        examples.append({
            'level': 2,
            'type': 'python_math',
            'concept': template['concept'],
            'code': code,
            'explanation': template['explanation']
        })

    return examples


def generate_level3_examples(num_samples: int = 5000) -> List[Dict]:
    """
    Generate Level 3: Algebra with Python.

    Topics:
    - Solving equations
    - Functions and transformations
    - Algebraic manipulation

    Args:
        num_samples: Number of examples to generate

    Returns:
        List of example dictionaries
    """
    examples = []
    templates = [
        # Solve linear equations
        {
            'concept': 'solve_linear',
            'code': '''# Solve: {a}x + {b} = {c}
# Rearrange: x = ({c} - {b}) / {a}
a, b, c = {a}, {b}, {c}
x = (c - b) / a
print(f"Solution: x = {{x}}")  # x = {solution}''',
            'explanation': 'Isolate variables by applying inverse operations'
        },
        # Quadratic formula
        {
            'concept': 'quadratic',
            'code': '''# Solve: {a}x² + {b}x + {c} = 0
import math
a, b, c = {a}, {b}, {c}
discriminant = b**2 - 4*a*c
x1 = (-b + math.sqrt(discriminant)) / (2*a)
x2 = (-b - math.sqrt(discriminant)) / (2*a)
print(f"Solutions: {{x1:.2f}}, {{x2:.2f}}")''',
            'explanation': 'Quadratic formula finds roots of quadratic equations'
        },
        # Function composition
        {
            'concept': 'composition',
            'code': '''# Function composition: f(g(x))
def f(x):
    return {m1}*x + {b1}

def g(x):
    return {m2}*x + {b2}

x = {x}
result = f(g(x))
print(f"f(g({{x}})) = {{result}}")  # {result_val}''',
            'explanation': 'Composition applies one function to the result of another'
        },
    ]

    for _ in range(num_samples):
        template = random.choice(templates)

        if template['concept'] == 'solve_linear':
            a, b = random.randint(2, 10), random.randint(1, 20)
            solution = random.randint(1, 10)
            c = a * solution + b
            code = template['code'].format(a=a, b=b, c=c, solution=solution)
        elif template['concept'] == 'quadratic':
            # Simple case with real roots
            a = random.randint(1, 3)
            root1, root2 = random.randint(-5, 5), random.randint(-5, 5)
            b = -a * (root1 + root2)
            c = a * root1 * root2
            code = template['code'].format(a=a, b=b, c=c)
        else:  # composition
            m1, b1 = random.randint(2, 5), random.randint(1, 10)
            m2, b2 = random.randint(2, 5), random.randint(1, 10)
            x = random.randint(1, 5)
            result_val = m1 * (m2 * x + b2) + b1
            code = template['code'].format(m1=m1, b1=b1, m2=m2, b2=b2, x=x, result_val=result_val)

        examples.append({
            'level': 3,
            'type': 'python_math',
            'concept': template['concept'],
            'code': code,
            'explanation': template['explanation']
        })

    return examples


def generate_level4_examples(num_samples: int = 5000) -> List[Dict]:
    """
    Generate Level 4: Pre-calculus with Python.

    Topics:
    - Trigonometry
    - Exponentials and logarithms
    - Sequences and series

    Args:
        num_samples: Number of examples to generate

    Returns:
        List of example dictionaries
    """
    examples = []
    templates = [
        # Trigonometry
        {
            'concept': 'trigonometry',
            'code': '''# Calculate sin, cos for angle in degrees
import math
angle_deg = {angle}
angle_rad = math.radians(angle_deg)
sin_val = math.sin(angle_rad)
cos_val = math.cos(angle_rad)
print(f"sin({{angle_deg}}°) = {{sin_val:.4f}}")
print(f"cos({{angle_deg}}°) = {{cos_val:.4f}}")''',
            'explanation': 'Trigonometric functions relate angles to ratios'
        },
        # Exponentials
        {
            'concept': 'exponential',
            'code': '''# Exponential growth: A = P * e^(rt)
import math
P = {P}  # Initial amount
r = {r}  # Growth rate
t = {t}  # Time
A = P * math.exp(r * t)
print(f"After {{t}} years: {{A:.2f}}")''',
            'explanation': 'Exponential functions model growth and decay'
        },
        # Logarithms
        {
            'concept': 'logarithm',
            'code': '''# Solve: {base}^x = {value}
# Using logarithms: x = log_{base}({value})
import math
base = {base}
value = {value}
x = math.log(value) / math.log(base)
print(f"{{base}}^{{x:.4f}} = {{value}}")''',
            'explanation': 'Logarithms are inverse of exponential functions'
        },
        # Sequences
        {
            'concept': 'sequences',
            'code': '''# Arithmetic sequence: a_n = a_1 + (n-1)d
a1 = {a1}  # First term
d = {d}   # Common difference
n = {n}   # Term number
an = a1 + (n - 1) * d
print(f"Term {{n}}: {{an}}")''',
            'explanation': 'Sequences follow patterns defined by formulas'
        },
    ]

    for _ in range(num_samples):
        template = random.choice(templates)

        if template['concept'] == 'trigonometry':
            angle = random.choice([0, 30, 45, 60, 90, 120, 180, 270, 360])
            code = template['code'].format(angle=angle)
        elif template['concept'] == 'exponential':
            P = random.randint(100, 1000)
            r = round(random.uniform(0.01, 0.1), 3)
            t = random.randint(1, 10)
            code = template['code'].format(P=P, r=r, t=t)
        elif template['concept'] == 'logarithm':
            base = random.choice([2, 3, 10])
            exponent = random.randint(2, 5)
            value = base ** exponent
            code = template['code'].format(base=base, value=value)
        else:  # sequences
            a1 = random.randint(1, 20)
            d = random.randint(1, 10)
            n = random.randint(5, 15)
            code = template['code'].format(a1=a1, d=d, n=n)

        examples.append({
            'level': 4,
            'type': 'python_math',
            'concept': template['concept'],
            'code': code,
            'explanation': template['explanation']
        })

    return examples


def generate_level5_examples(num_samples: int = 5000) -> List[Dict]:
    """
    Generate Level 5: Calculus & Statistics with Python.

    Topics:
    - Derivatives (numerical)
    - Integrals (numerical)
    - Basic statistics

    Args:
        num_samples: Number of examples to generate

    Returns:
        List of example dictionaries
    """
    examples = []
    templates = [
        # Numerical derivative
        {
            'concept': 'derivative',
            'code': '''# Approximate derivative: f'(x) ≈ [f(x+h) - f(x)] / h
def f(x):
    return {a}*x**2 + {b}*x + {c}

x = {x}
h = 0.0001
derivative = (f(x + h) - f(x)) / h
print(f"f'({{x}}) ≈ {{derivative:.4f}}")
# Exact: f'(x) = {exact}*x + {b}''',
            'explanation': 'Derivatives measure rate of change'
        },
        # Statistical mean and std
        {
            'concept': 'statistics',
            'code': '''# Calculate mean and standard deviation
import statistics
data = {data}
mean = statistics.mean(data)
stdev = statistics.stdev(data)
print(f"Mean: {{mean:.2f}}")
print(f"Std Dev: {{stdev:.2f}}")''',
            'explanation': 'Statistics summarize data distributions'
        },
        # Numerical integration
        {
            'concept': 'integration',
            'code': '''# Approximate integral using trapezoidal rule
def f(x):
    return {a}*x**2

a, b = {lower}, {upper}  # Interval
n = 100  # Number of trapezoids
h = (b - a) / n
integral = h * (f(a) + f(b)) / 2
for i in range(1, n):
    integral += h * f(a + i * h)
print(f"∫f(x)dx from {{a}} to {{b}} ≈ {{integral:.4f}}")''',
            'explanation': 'Integration finds area under curves'
        },
    ]

    for _ in range(num_samples):
        template = random.choice(templates)

        if template['concept'] == 'derivative':
            a, b, c = random.randint(1, 5), random.randint(1, 10), random.randint(1, 20)
            x = random.randint(1, 10)
            exact = 2 * a
            code = template['code'].format(a=a, b=b, c=c, x=x, exact=exact)
        elif template['concept'] == 'statistics':
            data = [random.randint(10, 100) for _ in range(10)]
            code = template['code'].format(data=data)
        else:  # integration
            a = random.randint(1, 5)
            lower, upper = 0, random.randint(5, 10)
            code = template['code'].format(a=a, lower=lower, upper=upper)

        examples.append({
            'level': 5,
            'type': 'python_math',
            'concept': template['concept'],
            'code': code,
            'explanation': template['explanation']
        })

    return examples


def create_train_val_split(examples: List[Dict], val_ratio: float = 0.2):
    """Split examples into train and validation sets."""
    random.shuffle(examples)
    split_idx = int(len(examples) * (1 - val_ratio))
    return examples[:split_idx], examples[split_idx:]


def save_dataset(examples: List[Dict], output_file: Path):
    """Save dataset to JSONL format."""
    output_file.parent.mkdir(parents=True, exist_ok=True)

    with open(output_file, 'w') as f:
        for example in examples:
            f.write(json.dumps(example) + '\n')

    print(f"✓ Saved {len(examples)} examples to {output_file}")


def main():
    """Generate Python math examples dataset."""
    print("=" * 60)
    print("Generating Python + Math Examples Dataset")
    print("=" * 60)

    # Generate examples for each level
    print("\n1. Generating Level 2 (pre-algebra with Python)...")
    level2 = generate_level2_examples(5000)
    print(f"   Generated {len(level2)} Level 2 examples")

    print("\n2. Generating Level 3 (algebra with Python)...")
    level3 = generate_level3_examples(5000)
    print(f"   Generated {len(level3)} Level 3 examples")

    print("\n3. Generating Level 4 (pre-calculus with Python)...")
    level4 = generate_level4_examples(5000)
    print(f"   Generated {len(level4)} Level 4 examples")

    print("\n4. Generating Level 5 (calculus & statistics with Python)...")
    level5 = generate_level5_examples(5000)
    print(f"   Generated {len(level5)} Level 5 examples")

    # Combine all examples
    all_examples = level2 + level3 + level4 + level5
    print(f"\n5. Total examples: {len(all_examples)}")

    # Create train/val split
    print("\n6. Creating train/val split (80/20)...")
    train_examples, val_examples = create_train_val_split(all_examples, val_ratio=0.2)
    print(f"   Train: {len(train_examples)} examples")
    print(f"   Val:   {len(val_examples)} examples")

    # Save datasets
    print("\n7. Saving datasets...")
    save_dataset(train_examples, OUTPUT_DIR / "train.jsonl")
    save_dataset(val_examples, OUTPUT_DIR / "val.jsonl")

    # Save level-specific files
    save_dataset(level2, OUTPUT_DIR / "level2.jsonl")
    save_dataset(level3, OUTPUT_DIR / "level3.jsonl")
    save_dataset(level4, OUTPUT_DIR / "level4.jsonl")
    save_dataset(level5, OUTPUT_DIR / "level5.jsonl")

    # Create dataset info
    info = {
        'dataset': 'python_math_examples',
        'levels': [2, 3, 4, 5],
        'level_descriptions': {
            '2': 'Pre-algebra: variables, expressions, simple functions',
            '3': 'Algebra: equations, transformations, composition',
            '4': 'Pre-calculus: trig, exponentials, sequences',
            '5': 'Calculus & Statistics: derivatives, integrals, stats'
        },
        'total_samples': len(all_examples),
        'train_samples': len(train_examples),
        'val_samples': len(val_examples),
        'level2_samples': len(level2),
        'level3_samples': len(level3),
        'level4_samples': len(level4),
        'level5_samples': len(level5),
        'split_ratio': 0.8,
        'generated': '2025-11-02'
    }

    with open(OUTPUT_DIR / "dataset_info.json", 'w') as f:
        json.dump(info, f, indent=2)

    print(f"\n✓ Dataset info saved to {OUTPUT_DIR / 'dataset_info.json'}")

    print("\n" + "=" * 60)
    print("✓ Python Math Examples Dataset Generation Complete!")
    print(f"Output directory: {OUTPUT_DIR}")
    print("=" * 60)

    # Show examples
    print("\nExample Level 2 (pre-algebra):")
    print(level2[0]['code'])

    print("\nExample Level 5 (calculus):")
    print(level5[0]['code'])


if __name__ == "__main__":
    random.seed(42)
    main()
