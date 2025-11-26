#!/usr/bin/env python3
"""
Generate Phase 3 Math content (2,500 iterations).

Phase 3: Middle School mathematics
- Pre-algebra and algebra
- Linear equations, systems, quadratics
- Geometry basics
- NO preamble
"""

import random
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
OUTPUT_DIR = BASE_DIR / "phase3_math"

def generate_linear_equations(count: int) -> list:
    """Generate linear equation problems."""
    problems = []
    random.seed(100)

    for _ in range(count):
        a = random.randint(1, 10)
        b = random.randint(-20, 20)
        c = random.randint(-50, 50)
        x = (c - b) // a if (c - b) % a == 0 else (c - b) / a

        problems.append(f"{a}x+{b}={c} → x={x:.2f}" if isinstance(x, float) else f"{a}x+{b}={c} → x={x}")

    return problems

def generate_systems_of_equations(count: int) -> list:
    """Generate systems of linear equations."""
    problems = []
    random.seed(101)

    for _ in range(count):
        # Simple systems
        x = random.randint(1, 10)
        y = random.randint(1, 10)

        # Generate coefficients that give this solution
        a1 = 1
        b1 = random.choice([1, -1])
        c1 = a1 * x + b1 * y

        a2 = random.choice([1, 2])
        b2 = random.choice([1, -1, 2])
        c2 = a2 * x + b2 * y

        problems.append(f"{a1}x+{b1}y={c1}, {a2}x+{b2}y={c2} → x={x}, y={y}")

    return problems

def generate_quadratic_equations(count: int) -> list:
    """Generate quadratic equations (factoring)."""
    problems = []
    random.seed(102)

    for _ in range(count):
        # Generate from roots
        r1 = random.randint(-5, 5)
        r2 = random.randint(-5, 5)

        # (x - r1)(x - r2) = x² - (r1+r2)x + r1*r2
        b = -(r1 + r2)
        c = r1 * r2

        if b >= 0:
            sign_b = "+"
        else:
            sign_b = ""
            b = abs(b)

        if c >= 0:
            sign_c = "+"
        else:
            sign_c = ""
            c = abs(c)

        problems.append(f"x²{sign_b}{b}x{sign_c}{c}=0 → x={r1} or x={r2}")

    return problems

def generate_word_problems(count: int) -> list:
    """Generate algebra word problems."""
    templates = [
        "A number increased by {a} equals {b}. Find the number. → x+{a}={b} → x={x}",
        "Twice a number minus {a} equals {b}. Find the number. → 2x-{a}={b} → x={x}",
        "Three consecutive integers sum to {s}. Find them. → x+(x+1)+(x+2)={s} → {n1},{n2},{n3}",
        "The length is {a} more than width. Perimeter is {p}. Find dimensions. → 2(x+(x+{a}))={p} → width={w}, length={l}",
    ]

    problems = []
    random.seed(103)

    for _ in range(count):
        template = random.choice(templates)

        if "consecutive" in template:
            n1 = random.randint(5, 20)
            s = n1 + (n1+1) + (n1+2)
            problems.append(template.format(s=s, n1=n1, n2=n1+1, n3=n1+2))
        elif "Perimeter" in template:
            w = random.randint(3, 10)
            a = random.randint(2, 5)
            l = w + a
            p = 2 * (w + l)
            problems.append(template.format(a=a, p=p, w=w, l=l))
        else:
            a = random.randint(1, 20)
            b = random.randint(10, 50)
            if "Twice" in template:
                x = (b + a) // 2
            else:
                x = b - a
            problems.append(template.format(a=a, b=b, x=x))

    return problems

def generate_geometry_problems(count: int) -> list:
    """Generate geometry problems."""
    problems = []
    random.seed(104)

    templates = [
        "Rectangle: length={l}, width={w} → Area={a}, Perimeter={p}",
        "Circle: radius={r} → Area={a:.2f}, Circumference={c:.2f}",
        "Triangle: base={b}, height={h} → Area={a}",
        "Pythagorean: a={a}, b={b} → c={c:.2f}",
    ]

    for _ in range(count):
        template = random.choice(templates)

        if "Rectangle" in template:
            l = random.randint(5, 15)
            w = random.randint(3, 10)
            a = l * w
            p = 2 * (l + w)
            problems.append(template.format(l=l, w=w, a=a, p=p))

        elif "Circle" in template:
            r = random.randint(3, 10)
            a = 3.14159 * r * r
            c = 2 * 3.14159 * r
            problems.append(template.format(r=r, a=a, c=c))

        elif "Triangle" in template:
            b = random.randint(5, 15)
            h = random.randint(4, 12)
            a = (b * h) // 2
            problems.append(template.format(b=b, h=h, a=a))

        elif "Pythagorean" in template:
            a = random.randint(3, 10)
            b = random.randint(4, 12)
            c = (a**2 + b**2) ** 0.5
            problems.append(template.format(a=a, b=b, c=c))

    return problems

def generate_phase3_math_iteration(iteration_idx: int) -> str:
    """
    Generate Phase 3 math iteration.

    Args:
        iteration_idx: 0-2,499 (within Phase 3 math domain)

    Returns:
        Iteration content (~16KB, NO preamble)
    """
    content_parts = []

    # Progression through topics
    if iteration_idx < 833:
        # Pre-algebra and linear equations
        content_parts.append("=== LINEAR EQUATIONS ===\n")
        content_parts.extend(generate_linear_equations(100))

    elif iteration_idx < 1666:
        # Systems and quadratics
        content_parts.append("=== SYSTEMS OF EQUATIONS ===\n")
        content_parts.extend(generate_systems_of_equations(30))

        content_parts.append("\n=== QUADRATIC EQUATIONS ===\n")
        content_parts.extend(generate_quadratic_equations(40))

        content_parts.append("\n=== WORD PROBLEMS ===\n")
        content_parts.extend(generate_word_problems(30))

    else:
        # Geometry
        content_parts.append("=== GEOMETRY ===\n")
        content_parts.extend(generate_geometry_problems(100))

    return "\n".join(content_parts) + "\n"

def main():
    print("=" * 70)
    print("Phase 3 Math Generation")
    print("=" * 70)
    print()
    print("Target: 2,500 iterations")
    print("Topics: Pre-algebra, Algebra, Geometry")
    print("Preamble: NONE")
    print()

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Generate iterations
    print("Generating iterations...")
    print("-" * 70)

    for iteration in range(2500):
        content = generate_phase3_math_iteration(iteration)

        filepath = OUTPUT_DIR / f"iteration_{iteration:05d}.txt"
        filepath.write_text(content, encoding='utf-8')

        if (iteration + 1) % 500 == 0:
            print(f"  Generated {iteration + 1:,} / 2,500 iterations...")

    print()
    print("=" * 70)
    print("✓ Phase 3 Math Generation Complete")
    print("=" * 70)
    print(f"  Output: {OUTPUT_DIR}/")
    print(f"  Files: 2,500 iterations")

    # Sample file stats
    sample = OUTPUT_DIR / "iteration_00000.txt"
    if sample.exists():
        size = sample.stat().st_size
        print(f"  Sample size: {size:,} bytes (~{size/1024:.1f}KB)")

if __name__ == "__main__":
    main()
