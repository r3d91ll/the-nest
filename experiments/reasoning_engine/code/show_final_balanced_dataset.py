"""
Show final balanced dataset with all components
"""

from pathlib import Path

PROCESSED_DIR = Path("experiments/reasoning_engine/data/processed")

# Balanced dataset components
balanced_benchmarks = [
    ('MATH', 'Competition Mathematics'),
    ('gsm8k_balanced', 'Grade School Math'),
    ('arc', 'Abstract Visual Reasoning'),
    ('logic_reasoning', 'Syllogisms & Conditionals'),
    ('lsat', 'Law School Analytical'),
    ('folio', 'First-Order Logic'),
    ('mbpp', 'Programming/Algorithms'),
    ('gutenberg', 'Literature & Narrative'),
]

print("="*80)
print("FINAL BALANCED MULTI-DOMAIN DATASET")
print("="*80)
print()

benchmarks = []

for name, domain in balanced_benchmarks:
    train_file = PROCESSED_DIR / name / "train.txt"
    test_file = PROCESSED_DIR / name / "test.txt"

    if not (train_file.exists() and test_file.exists()):
        print(f"⚠ Missing: {name}")
        continue

    with open(train_file, 'r', encoding='utf-8', errors='ignore') as f:
        train_content = f.read()
    with open(test_file, 'r', encoding='utf-8', errors='ignore') as f:
        test_content = f.read()

    # Count problems
    train_count = max(
        train_content.count("=== END PROBLEM ==="),
        train_content.count("=== End ===")
    )
    test_count = max(
        test_content.count("=== END PROBLEM ==="),
        test_content.count("=== End ===")
    )

    # ARC special case
    if train_count == 0 and test_count == 0 and name == 'arc':
        train_lines = len([l for l in train_content.split('\n') if l.strip()])
        test_lines = len([l for l in test_content.split('\n') if l.strip()])
        train_count = train_lines // 25
        test_count = test_lines // 25

    benchmarks.append({
        'name': name,
        'domain': domain,
        'train': train_count,
        'test': test_count,
    })

# Calculate totals
total_train = sum(b['train'] for b in benchmarks)
total_test = sum(b['test'] for b in benchmarks)

print(f"{'#':<4} {'Benchmark':<20} {'Domain':<30} {'Train':<10} {'Test':<10} {'% Train'}")
print("-"*80)

for i, b in enumerate(benchmarks, 1):
    pct = 100 * b['train'] / total_train
    bar_length = int(pct / 2)
    bar = "█" * bar_length

    print(f"{i:<4} {b['name']:<20} {b['domain']:<30} {b['train']:<10} {b['test']:<10} {pct:>5.1f}%")
    if bar:
        print(f"     {bar}")

print("-"*80)
print(f"{'':>4} {'TOTAL':<20} {'':30} {total_train:<10} {total_test:<10} 100.0%")

print()
print("="*80)
print("BALANCE ANALYSIS")
print("="*80)
print()

print("REASONING vs GENERAL KNOWLEDGE:")
reasoning_domains = [
    'MATH', 'gsm8k_balanced', 'arc', 'logic_reasoning', 'lsat', 'folio', 'mbpp'
]
general_domains = ['gutenberg']

reasoning_train = sum(b['train'] for b in benchmarks if b['name'] in reasoning_domains)
general_train = sum(b['train'] for b in benchmarks if b['name'] in general_domains)

print(f"  Reasoning domains (7): {reasoning_train} train ({100*reasoning_train/total_train:.1f}%)")
print(f"  General knowledge (1): {general_train} train ({100*general_train/total_train:.1f}%)")
print()

print("COVERAGE WITH UNIFORM SAMPLING (5000 iters, batch 32):")
total_samples = 5000 * 32
samples_per_domain = total_samples / len(benchmarks)

print(f"  Total samples during training: {total_samples:,}")
print(f"  Samples per domain: {samples_per_domain:,.0f} ({100/len(benchmarks):.1f}%)")
print()

coverages = []
for b in benchmarks:
    coverage = samples_per_domain / b['train'] if b['train'] > 0 else 0
    coverages.append((b['name'], b['train'], coverage))
    print(f"  {b['name']:<20} {b['train']:>4} examples × {coverage:>5.1f} = {samples_per_domain:>6,.0f} samples")

print()
min_cov = min(coverages, key=lambda x: x[2])
max_cov = max(coverages, key=lambda x: x[2])

print(f"Coverage range: {min_cov[2]:.1f}x to {max_cov[2]:.1f}x")
print(f"  Most covered: {max_cov[0]} ({max_cov[2]:.1f}x)")
print(f"  Least covered: {min_cov[0]} ({min_cov[2]:.1f}x)")
print(f"  Ratio: {max_cov[2] / min_cov[2]:.1f}x")
print()

print("Compare to UNBALANCED dataset:")
print(f"  Was: 1.3x (ethics) to 244x (lsat) = 188x ratio")
print(f"  Now: {min_cov[2]:.1f}x to {max_cov[2]:.1f}x = {max_cov[2] / min_cov[2]:.1f}x ratio")
print(f"  Improvement: {188 / (max_cov[2] / min_cov[2]):.1f}x more balanced!")
print()

print("="*80)
print("DATASET READY FOR MULTI-DOMAIN TRAINING!")
print("="*80)
print()
print(f"✓ {len(benchmarks)} balanced domains")
print(f"✓ {total_train:,} train examples")
print(f"✓ {total_test:,} test examples")
print(f"✓ Strong reasoning emphasis (7 out of 8 domains)")
print(f"✓ Balanced coverage ({min_cov[2]:.1f}x to {max_cov[2]:.1f}x range)")
print()
