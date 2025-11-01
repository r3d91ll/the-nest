"""
Create Balanced Multi-Domain Dataset with Strong Reasoning Emphasis

CORE REASONING DOMAINS (keep all):
1. MATH - Competition Math (500 train)
2. GSM8K - Grade School Math (1,494 train)
3. ARC - Abstract Reasoning (319 train)
4. Logic Reasoning - Logical Reasoning (200 train)
5. LSAT - Law School Reasoning (82 train)
6. FOLIO - First-Order Logic (240 train)
7. MBPP - Programming/Algorithmic Reasoning (194 train)

REMOVE:
- Ethics (too dominant at 15,895, not core reasoning)

ADD GENERAL KNOWLEDGE:
8. Wikipedia - General knowledge, facts, reasoning in context
9. Project Gutenberg - Literature, narrative reasoning, comprehension

TARGET: ~500-1500 examples per domain for balance
"""

import random
import requests
from pathlib import Path
from tqdm import tqdm

SEED = 42
random.seed(SEED)

PROCESSED_DIR = Path("experiments/reasoning_engine/data/processed")

print("="*80)
print("CREATING BALANCED MULTI-DOMAIN REASONING DATASET")
print("="*80)
print()

# First, let's see current reasoning benchmarks
reasoning_benchmarks = {
    'MATH': 500,
    'gsm8k': 1494,
    'arc': 319,
    'logic_reasoning': 200,
    'lsat': 82,
    'folio': 240,
    'mbpp': 194,
}

print("CURRENT REASONING BENCHMARKS:")
print("-"*80)
for name, count in sorted(reasoning_benchmarks.items(), key=lambda x: x[1], reverse=True):
    print(f"  {name:<20} {count:>6} train examples")
print("-"*80)
total_reasoning = sum(reasoning_benchmarks.values())
print(f"  TOTAL (reasoning)    {total_reasoning:>6} train examples")
print()

# Calculate target size for new datasets
target_per_domain = 500  # Aim for ~500 examples per domain
target_total = len(reasoning_benchmarks) * target_per_domain + 2 * target_per_domain  # +2 for wiki & gutenberg

print(f"TARGET DATASET SIZE:")
print(f"  → 9 domains × ~{target_per_domain} examples = ~{target_total:,} total")
print(f"  → Each domain gets ~11% of training")
print(f"  → Uniform sampling = each example seen ~18-20x (vs 244x for LSAT currently)")
print()

print("="*80)
print("PLAN")
print("="*80)
print()
print("KEEP (7 reasoning domains):")
print("  ✓ MATH (500)")
print("  ✓ GSM8K (1,494) - will subsample to ~500")
print("  ✓ ARC (319)")
print("  ✓ Logic Reasoning (200)")
print("  ✓ LSAT (82) - small but important for law reasoning")
print("  ✓ FOLIO (240)")
print("  ✓ MBPP (194)")
print()
print("REMOVE:")
print("  ✗ Ethics (15,895) - too dominant, not core reasoning")
print()
print("ADD (2 general knowledge domains):")
print("  + Wikipedia - Sample ~500 diverse articles")
print("  + Project Gutenberg - Sample ~500 book passages")
print()

# Ask for confirmation
print("="*80)
print("PROPOSED BALANCED DATASET")
print("="*80)
print()
print(f"{'Domain':<25} {'Train Examples':<15} {'% of Total'}")
print("-"*80)

proposed = [
    ('MATH', 500, 'Competition Mathematics'),
    ('GSM8K (subsampled)', 500, 'Grade School Math'),
    ('ARC', 319, 'Abstract Visual Reasoning'),
    ('Logic Reasoning', 200, 'Syllogisms & Conditionals'),
    ('LSAT', 82, 'Law School Analytical'),
    ('FOLIO', 240, 'First-Order Logic'),
    ('MBPP', 194, 'Programming/Algorithms'),
    ('Wikipedia', 500, 'General Knowledge'),
    ('Project Gutenberg', 500, 'Literature & Narrative'),
]

total_proposed = sum(p[1] for p in proposed)
for name, count, desc in proposed:
    pct = 100 * count / total_proposed
    print(f"{name:<25} {count:<15} {pct:>5.1f}%  ({desc})")

print("-"*80)
print(f"{'TOTAL':<25} {total_proposed:<15} 100.0%")
print()
print(f"Coverage with uniform sampling (5000 iters, batch 32):")
print(f"  → Each domain gets 11.1% of batches")
print(f"  → {160000 * 0.111:,.0f} samples per domain")
print(f"  → Smallest (LSAT 82): ~{160000 * 0.111 / 82:.1f}x coverage")
print(f"  → Largest (MATH/Wiki/Gutenberg 500): ~{160000 * 0.111 / 500:.1f}x coverage")
print(f"  → Much more balanced! (vs 244x and 1.3x currently)")
print()

print("="*80)
print("NEXT STEPS")
print("="*80)
print()
print("1. Subsample GSM8K to ~500 examples")
print("2. Download Wikipedia sample (~500 articles)")
print("3. Download Project Gutenberg sample (~500 passages)")
print("4. Remove ethics from training pipeline")
print("5. Create new balanced dataloader")
print()
print("Proceed? (This script will show the plan, then create download scripts)")
print()
