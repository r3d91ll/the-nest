"""
Show benchmark spread by TEST examples (largest to smallest)
"""

from pathlib import Path

PROCESSED_DIR = Path("experiments/reasoning_engine/data/processed")

# All benchmarks including deprecated
ALL_BENCHMARKS = [
    'gsm8k',
    'MATH',
    'arc',
    'mbpp',
    'ethics',
    'logic_reasoning',
    'lsat',
    'folio',
    'humaneval',
    'prontoqa'
]

domains_map = {
    'gsm8k': 'Grade School Math',
    'MATH': 'Competition Math',
    'arc': 'Abstract Reasoning',
    'mbpp': 'Python Programming',
    'ethics': 'Moral Reasoning',
    'logic_reasoning': 'Logical Reasoning',
    'lsat': 'Law School Reasoning',
    'folio': 'First-Order Logic',
    'humaneval': 'Code Generation',
    'prontoqa': 'Logic (deprecated)'
}

print("="*100)
print("BENCHMARK SPREAD BY TEST EXAMPLES (Largest to Smallest)")
print("="*100)
print()

# Collect benchmark data
benchmarks = []

for benchmark_name in ALL_BENCHMARKS:
    train_file = PROCESSED_DIR / benchmark_name / "train.txt"
    test_file = PROCESSED_DIR / benchmark_name / "test.txt"

    if not (train_file.exists() and test_file.exists()):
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
    if train_count == 0 and test_count == 0:
        train_lines = len([l for l in train_content.split('\n') if l.strip()])
        test_lines = len([l for l in test_content.split('\n') if l.strip()])
        train_count = train_lines // 25
        test_count = test_lines // 25

    benchmarks.append({
        'name': benchmark_name,
        'domain': domains_map.get(benchmark_name, 'Unknown'),
        'train': train_count,
        'test': test_count,
        'total': train_count + test_count,
        'deprecated': benchmark_name in ['humaneval', 'prontoqa']
    })

# Sort by TEST size descending
benchmarks.sort(key=lambda x: x['test'], reverse=True)

# Calculate totals
total_train = sum(b['train'] for b in benchmarks)
total_test = sum(b['test'] for b in benchmarks)
total_all = total_train + total_test

# Core benchmarks only (excluding deprecated)
core_benchmarks = [b for b in benchmarks if not b['deprecated']]
core_total_test = sum(b['test'] for b in core_benchmarks)

print(f"{'#':<4} {'Benchmark':<20} {'Domain':<25} {'Train':<10} {'Test':<10} {'% of Test':<12} {'Status'}")
print("-"*100)

for i, b in enumerate(benchmarks, 1):
    pct_test = 100 * b['test'] / total_test
    status = "DEPRECATED" if b['deprecated'] else "CORE"

    # Visual bar for test percentage
    bar_length = int(pct_test / 2)  # Scale to 50 chars max
    bar = "█" * bar_length

    print(f"{i:<4} {b['name']:<20} {b['domain']:<25} {b['train']:<10} {b['test']:<10} {pct_test:>5.1f}%        {status}")
    if bar:
        print(f"     {bar}")

print("-"*100)
print(f"{'':>4} {'TOTAL (ALL)':<20} {'':25} {total_train:<10} {total_test:<10} 100.0%")
print(f"{'':>4} {'TOTAL (CORE ONLY)':<20} {'':25} {sum(b['train'] for b in core_benchmarks):<10} {core_total_test:<10} {100*core_total_test/total_test:>5.1f}%")

print()
print("="*100)
print("TEST SET ANALYSIS")
print("="*100)
print()
print("CORE BENCHMARKS (8 used for training):")
print()

for b in core_benchmarks:
    pct = 100 * b['test'] / core_total_test
    blocks = b['test'] // 1000  # Each block = 1000 test examples
    bar = "█" * blocks
    print(f"{b['name']:<20} {b['test']:>6} test examples ({pct:>5.1f}% of test set) {bar}")

print()
print(f"Core test set total: {core_total_test:,} examples")

print()
print("="*100)
print("ETHICS DOMINANCE IN TEST SET")
print("="*100)
print()

ethics_test = next(b['test'] for b in benchmarks if b['name'] == 'ethics')
ethics_pct = 100 * ethics_test / core_total_test

print(f"Ethics test examples: {ethics_test:,}")
print(f"Ethics % of test set: {ethics_pct:.1f}%")
print()
print("If Ethics dominates both train (84%) and test ({}%), the model".format(int(ethics_pct)))
print("will essentially become an 'Ethics specialist' rather than multi-domain.")
print()

# Show what happens if we cap ethics
print("="*100)
print("WHAT IF WE CAP ETHICS?")
print("="*100)
print()

ethics_cap_options = [2000, 1500, 1000, 500]

for cap in ethics_cap_options:
    # Recalculate assuming ethics capped
    capped_total_train = sum(b['train'] if b['name'] != 'ethics' else min(b['train'], cap) for b in core_benchmarks)
    ethics_capped_pct = 100 * min(benchmarks[0]['train'], cap) / capped_total_train

    print(f"Cap ethics at {cap:>4} train examples:")
    print(f"  → Total train: {capped_total_train:>6} examples")
    print(f"  → Ethics would be {ethics_capped_pct:>5.1f}% of train set (vs 84.0% now)")
    print()
