#!/usr/bin/env python3
"""
Generate L3 Math Primitives Dataset

Creates math fundamentals that prepare for L4 CS concepts:
- Variables and assignment
- Functions and evaluation
- Boolean logic
- Basic algebra
- Conditional reasoning

Output: training-datasets/math_primitives.jsonl
"""

import json
import random
from pathlib import Path
from typing import List, Dict

# Variable names
VARS = ['x', 'y', 'z', 'a', 'b', 'c', 'n', 'm', 'p', 'q']


def generate_variable_examples() -> List[Dict]:
    """Generate variable assignment and evaluation examples"""
    examples = []

    for _ in range(200):
        var = random.choice(VARS)
        value = random.randint(1, 100)

        # Assignment
        examples.append({
            "input": f"Let {var} = {value}. What is {var}?",
            "output": str(value),
            "level": 3,
            "level_name": "Middle School",
            "task": "variable_eval"
        })

        # Simple arithmetic
        op = random.choice(['+', '-', '*'])
        const = random.randint(1, 10)
        if op == '+':
            result = value + const
            expr = f"{var} + {const}"
        elif op == '-':
            result = value - const
            expr = f"{var} - {const}"
        else:
            result = value * const
            expr = f"{var} * {const}"

        examples.append({
            "input": f"Let {var} = {value}. What is {expr}?",
            "output": str(result),
            "level": 3,
            "level_name": "Middle School",
            "task": "variable_arithmetic"
        })

    return examples


def generate_function_examples() -> List[Dict]:
    """Generate function definition and evaluation examples"""
    examples = []

    for _ in range(200):
        # Simple linear functions: f(x) = ax + b
        a = random.randint(2, 10)
        b = random.randint(0, 10)
        x_val = random.randint(1, 10)
        result = a * x_val + b

        examples.append({
            "input": f"Define f(x) = {a}x + {b}. What is f({x_val})?",
            "output": str(result),
            "level": 3,
            "level_name": "Middle School",
            "task": "function_eval"
        })

        # Function composition: g(x) = x^2
        x_val = random.randint(1, 10)
        result = x_val ** 2

        examples.append({
            "input": f"Define g(x) = x^2. What is g({x_val})?",
            "output": str(result),
            "level": 3,
            "level_name": "Middle School",
            "task": "function_eval"
        })

    return examples


def generate_boolean_logic_examples() -> List[Dict]:
    """Generate boolean logic examples (prepares for conditionals in L4)"""
    examples = []

    # Truth tables
    for _ in range(100):
        a = random.choice([True, False])
        b = random.choice([True, False])

        # AND
        result = a and b
        examples.append({
            "input": f"What is {a} AND {b}?",
            "output": str(result),
            "level": 3,
            "level_name": "Middle School",
            "task": "boolean_and"
        })

        # OR
        result = a or b
        examples.append({
            "input": f"What is {a} OR {b}?",
            "output": str(result),
            "level": 3,
            "level_name": "Middle School",
            "task": "boolean_or"
        })

        # NOT
        result = not a
        examples.append({
            "input": f"What is NOT {a}?",
            "output": str(result),
            "level": 3,
            "level_name": "Middle School",
            "task": "boolean_not"
        })

    return examples


def generate_conditional_examples() -> List[Dict]:
    """Generate conditional reasoning examples (IF-THEN)"""
    examples = []

    for _ in range(150):
        x = random.randint(1, 20)
        threshold = random.randint(5, 15)

        # Greater than
        if x > threshold:
            result = "yes"
        else:
            result = "no"

        examples.append({
            "input": f"Is {x} greater than {threshold}?",
            "output": result,
            "level": 3,
            "level_name": "Middle School",
            "task": "conditional_gt"
        })

        # Less than
        if x < threshold:
            result = "yes"
        else:
            result = "no"

        examples.append({
            "input": f"Is {x} less than {threshold}?",
            "output": result,
            "level": 3,
            "level_name": "Middle School",
            "task": "conditional_lt"
        })

    return examples


def generate_algebra_examples() -> List[Dict]:
    """Generate basic algebra examples"""
    examples = []

    for _ in range(150):
        # Solve for x: ax + b = c
        a = random.randint(2, 10)
        b = random.randint(1, 20)
        c = random.randint(10, 50)

        # x = (c - b) / a
        if (c - b) % a == 0:  # Only integer solutions
            x = (c - b) // a

            examples.append({
                "input": f"Solve for x: {a}x + {b} = {c}",
                "output": f"x = {x}",
                "level": 3,
                "level_name": "Middle School",
                "task": "algebra_solve"
            })

    # Simplify expressions
    for _ in range(100):
        a = random.randint(2, 10)
        b = random.randint(1, 10)
        var = random.choice(['x', 'y', 'z'])

        # Simplify: ax + bx = (a+b)x
        result_coeff = a + b

        examples.append({
            "input": f"Simplify: {a}{var} + {b}{var}",
            "output": f"{result_coeff}{var}",
            "level": 3,
            "level_name": "Middle School",
            "task": "algebra_simplify"
        })

    return examples


def generate_comparison_examples() -> List[Dict]:
    """Generate comparison examples (prepares for control flow)"""
    examples = []

    for _ in range(100):
        a = random.randint(1, 50)
        b = random.randint(1, 50)

        # Equal
        examples.append({
            "input": f"Is {a} equal to {b}?",
            "output": str(a == b),
            "level": 3,
            "level_name": "Middle School",
            "task": "comparison_eq"
        })

        # Max/Min
        examples.append({
            "input": f"What is the maximum of {a} and {b}?",
            "output": str(max(a, b)),
            "level": 3,
            "level_name": "Middle School",
            "task": "comparison_max"
        })

        examples.append({
            "input": f"What is the minimum of {a} and {b}?",
            "output": str(min(a, b)),
            "level": 3,
            "level_name": "Middle School",
            "task": "comparison_min"
        })

    return examples


def main():
    """Generate math primitives dataset"""
    print("=" * 70)
    print("L3 MATH PRIMITIVES DATASET GENERATION")
    print("=" * 70)
    print()

    print("📝 Generating examples...")
    all_examples = []

    # Variables
    print("   Variables and assignment...")
    var_examples = generate_variable_examples()
    all_examples.extend(var_examples)
    print(f"      ✅ {len(var_examples)} examples")

    # Functions
    print("   Functions and evaluation...")
    func_examples = generate_function_examples()
    all_examples.extend(func_examples)
    print(f"      ✅ {len(func_examples)} examples")

    # Boolean logic
    print("   Boolean logic...")
    bool_examples = generate_boolean_logic_examples()
    all_examples.extend(bool_examples)
    print(f"      ✅ {len(bool_examples)} examples")

    # Conditionals
    print("   Conditional reasoning...")
    cond_examples = generate_conditional_examples()
    all_examples.extend(cond_examples)
    print(f"      ✅ {len(cond_examples)} examples")

    # Algebra
    print("   Basic algebra...")
    algebra_examples = generate_algebra_examples()
    all_examples.extend(algebra_examples)
    print(f"      ✅ {len(algebra_examples)} examples")

    # Comparisons
    print("   Comparisons...")
    comp_examples = generate_comparison_examples()
    all_examples.extend(comp_examples)
    print(f"      ✅ {len(comp_examples)} examples")

    print(f"\n   Total examples: {len(all_examples)}")

    # Shuffle
    random.shuffle(all_examples)

    # Save to JSONL
    output_file = Path(__file__).parent / "math_primitives.jsonl"
    print(f"\n💾 Saving to {output_file}...")
    with open(output_file, 'w') as f:
        for example in all_examples:
            f.write(json.dumps(example) + '\n')

    print(f"   ✅ Saved {len(all_examples)} examples")

    # Show sample
    print("\n📊 Sample examples:")
    for i, example in enumerate(random.sample(all_examples, 5)):
        print(f"   {i+1}. Input: {example['input']}")
        print(f"      Output: {example['output']}")
        print(f"      Task: {example['task']}")
        print()

    print("=" * 70)
    print("SKILLS PREPARED FOR L4:")
    print("=" * 70)
    print("✅ Variable declaration and assignment")
    print("✅ Function definition and evaluation")
    print("✅ Boolean logic (AND, OR, NOT)")
    print("✅ Conditional reasoning (IF-THEN)")
    print("✅ Algebraic manipulation")
    print("✅ Comparison operators")
    print("\n→ Model is now ready to learn:")
    print("  - OS commands (uses variables)")
    print("  - Basic coding (uses functions, conditionals)")
    print("  - File operations (uses boolean logic)")
    print("=" * 70)


if __name__ == "__main__":
    main()
