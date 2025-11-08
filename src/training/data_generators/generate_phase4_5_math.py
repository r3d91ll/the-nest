#!/usr/bin/env python3
"""
Generate Phase 4 and Phase 5 Math content.

Phase 4 (High School - 2,500 iterations):
- Pre-calculus (functions, trig, logs)
- Early calculus (limits, derivatives, integrals)
- NO preamble

Phase 5 (College - 3,333 iterations):
- Advanced calculus
- Differential equations
- Series and sequences
- Multivariable calculus
- NO preamble
"""

import random
import math
from pathlib import Path

# Paths
BASE_DIR = Path(__file__).parent
PHASE4_OUTPUT = BASE_DIR / "phase4_math"
PHASE5_OUTPUT = BASE_DIR / "phase5_math"

# Phase 4: Pre-calculus and Early Calculus

def generate_functions(count: int) -> list:
    """Generate function evaluation problems."""
    problems = []
    random.seed(200)

    for _ in range(count):
        # f(x) = ax² + bx + c
        a = random.randint(1, 5)
        b = random.randint(-10, 10)
        c = random.randint(-10, 10)
        x = random.randint(-5, 5)
        result = a * x**2 + b * x + c

        problems.append(f"f(x)={a}x²+{b}x+{c}, f({x})={result}")

    return problems

def generate_trig_problems(count: int) -> list:
    """Generate trigonometry problems."""
    problems = []
    values = {
        '0': (0, 1, 0),
        'π/6': (0.5, math.sqrt(3)/2, math.sqrt(3)/3),
        'π/4': (math.sqrt(2)/2, math.sqrt(2)/2, 1),
        'π/3': (math.sqrt(3)/2, 0.5, math.sqrt(3)),
        'π/2': (1, 0, float('inf')),
    }

    for angle, (sin_val, cos_val, tan_val) in values.items():
        problems.append(f"sin({angle})={sin_val:.3f}")
        problems.append(f"cos({angle})={cos_val:.3f}")
        if tan_val != float('inf'):
            problems.append(f"tan({angle})={tan_val:.3f}")

    return problems[:count]

def generate_limits(count: int) -> list:
    """Generate limit problems."""
    problems = []

    # Basic limits
    problems.append("lim(x→2)(x²+3x-1) = 9")
    problems.append("lim(x→0)(sin(x)/x) = 1")
    problems.append("lim(x→∞)(1/x) = 0")
    problems.append("lim(x→0)((e^x-1)/x) = 1")
    problems.append("lim(x→0)((1+x)^n-1)/x = n")

    return problems[:count]

def generate_derivatives(count: int) -> list:
    """Generate derivative problems."""
    problems = []

    # Power rule
    for n in range(2, 10):
        problems.append(f"d/dx(x^{n}) = {n}x^{n-1}")

    # Common derivatives
    problems.append("d/dx(e^x) = e^x")
    problems.append("d/dx(ln(x)) = 1/x")
    problems.append("d/dx(sin(x)) = cos(x)")
    problems.append("d/dx(cos(x)) = -sin(x)")
    problems.append("d/dx(tan(x)) = sec²(x)")

    # Product rule examples
    problems.append("d/dx(x²·sin(x)) = 2x·sin(x) + x²·cos(x)")
    problems.append("d/dx(e^x·x³) = e^x·x³ + e^x·3x²")

    return problems[:count]

def generate_integrals(count: int) -> list:
    """Generate integral problems."""
    problems = []

    # Power rule
    for n in range(2, 8):
        problems.append(f"∫x^{n} dx = x^{n+1}/{n+1} + C")

    # Common integrals
    problems.append("∫(1/x) dx = ln|x| + C")
    problems.append("∫e^x dx = e^x + C")
    problems.append("∫sin(x) dx = -cos(x) + C")
    problems.append("∫cos(x) dx = sin(x) + C")
    problems.append("∫sec²(x) dx = tan(x) + C")

    # Definite integrals
    problems.append("∫[0 to 1] x² dx = 1/3")
    problems.append("∫[0 to π] sin(x) dx = 2")
    problems.append("∫[1 to e] (1/x) dx = 1")

    return problems[:count]

def generate_phase4_math_iteration(iteration_idx: int) -> str:
    """Generate Phase 4 math iteration."""
    content_parts = []

    if iteration_idx < 833:
        # Pre-calculus: functions and trig
        content_parts.append("=== FUNCTIONS ===\n")
        content_parts.extend(generate_functions(50))

        content_parts.append("\n=== TRIGONOMETRY ===\n")
        content_parts.extend(generate_trig_problems(50))

    elif iteration_idx < 1666:
        # Limits and derivatives
        content_parts.append("=== LIMITS ===\n")
        content_parts.extend(generate_limits(30))

        content_parts.append("\n=== DERIVATIVES ===\n")
        content_parts.extend(generate_derivatives(70))

    else:
        # Integrals
        content_parts.append("=== INTEGRALS ===\n")
        content_parts.extend(generate_integrals(100))

    return "\n".join(content_parts) + "\n"

# Phase 5: Advanced Calculus

def generate_differential_equations(count: int) -> list:
    """Generate differential equation problems."""
    problems = []

    # First-order separable
    problems.append("dy/dx = xy → ∫dy/y = ∫x dx → ln|y| = x²/2 + C")
    problems.append("dy/dx = y → ∫dy/y = ∫dx → ln|y| = x + C → y = Ae^x")

    # Second-order linear
    problems.append("y'' - 5y' + 6y = 0 → r² - 5r + 6 = 0 → r=2,3 → y=c₁e^(2x)+c₂e^(3x)")
    problems.append("y'' + 4y = 0 → r² + 4 = 0 → r=±2i → y=c₁cos(2x)+c₂sin(2x)")

    return problems[:count]

def generate_series_problems(count: int) -> list:
    """Generate series and sequence problems."""
    problems = []

    # Geometric series
    problems.append("Σ(1/2^n) = 1/(1-1/2) = 2")
    problems.append("Σ(1/3^n) = 1/(1-1/3) = 3/2")

    # Taylor series
    problems.append("e^x = 1 + x + x²/2! + x³/3! + ...")
    problems.append("sin(x) = x - x³/3! + x⁵/5! - ...")
    problems.append("cos(x) = 1 - x²/2! + x⁴/4! - ...")
    problems.append("ln(1+x) = x - x²/2 + x³/3 - x⁴/4 + ...")

    return problems[:count]

def generate_multivariable_calculus(count: int) -> list:
    """Generate multivariable calculus problems."""
    problems = []

    # Partial derivatives
    problems.append("f(x,y)=x²y+3xy², ∂f/∂x=2xy+3y², ∂f/∂y=x²+6xy")
    problems.append("f(x,y)=e^(xy), ∂f/∂x=ye^(xy), ∂f/∂y=xe^(xy)")

    # Double integrals
    problems.append("∬[R] xy dA where R=[0,1]×[0,2] = ∫₀¹∫₀² xy dy dx = 1")

    return problems[:count]

def generate_phase5_math_iteration(iteration_idx: int) -> str:
    """Generate Phase 5 math iteration."""
    content_parts = []

    if iteration_idx < 1111:
        # Advanced derivatives and integrals
        content_parts.append("=== ADVANCED CALCULUS ===\n")
        content_parts.extend(generate_derivatives(50))
        content_parts.append("\n")
        content_parts.extend(generate_integrals(50))

    elif iteration_idx < 2222:
        # Differential equations and series
        content_parts.append("=== DIFFERENTIAL EQUATIONS ===\n")
        content_parts.extend(generate_differential_equations(50))

        content_parts.append("\n=== SERIES AND SEQUENCES ===\n")
        content_parts.extend(generate_series_problems(50))

    else:
        # Multivariable calculus
        content_parts.append("=== MULTIVARIABLE CALCULUS ===\n")
        content_parts.extend(generate_multivariable_calculus(100))

    return "\n".join(content_parts) + "\n"

def main():
    print("=" * 70)
    print("Phase 4 & 5 Math Generation")
    print("=" * 70)
    print()

    # Generate Phase 4
    print("Generating Phase 4 iterations (2,500)...")
    PHASE4_OUTPUT.mkdir(parents=True, exist_ok=True)

    for iteration in range(2500):
        content = generate_phase4_math_iteration(iteration)
        filepath = PHASE4_OUTPUT / f"iteration_{iteration:05d}.txt"
        filepath.write_text(content, encoding='utf-8')

        if (iteration + 1) % 500 == 0:
            print(f"  Generated {iteration + 1:,} / 2,500 iterations...")

    print("  ✓ Phase 4 complete")
    print()

    # Generate Phase 5
    print("Generating Phase 5 iterations (3,333)...")
    PHASE5_OUTPUT.mkdir(parents=True, exist_ok=True)

    for iteration in range(3333):
        content = generate_phase5_math_iteration(iteration)
        filepath = PHASE5_OUTPUT / f"iteration_{iteration:05d}.txt"
        filepath.write_text(content, encoding='utf-8')

        if (iteration + 1) % 500 == 0:
            print(f"  Generated {iteration + 1:,} / 3,333 iterations...")

    print("  ✓ Phase 5 complete")
    print()

    print("=" * 70)
    print("✓ Phase 4 & 5 Math Generation Complete")
    print("=" * 70)
    print(f"  Phase 4 output: {PHASE4_OUTPUT}/")
    print(f"  Phase 5 output: {PHASE5_OUTPUT}/")

if __name__ == "__main__":
    main()
