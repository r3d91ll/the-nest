"""
Show complete benchmark spread with clear visualization
"""

from pathlib import Path

PROCESSED_DIR = Path("experiments/reasoning_engine/data/processed")

# Core benchmarks (excluding deprecated)
CORE_BENCHMARKS = [
    'gsm8k',
    'MATH',
    'arc',
    'mbpp',
    'ethics',
    'logic_reasoning',
    'lsat',
    'folio'
]

domains_map = {
    'gsm8k': 'Grade School Math',
    'MATH': 'Competition Math',
    'arc': 'Abstract Reasoning',
    'mbpp': 'Python Programming',
    'ethics': 'Moral Reasoning',
    'logic_reasoning': 'Logical Reasoning',
    'lsat': 'Law School Reasoning',
    'folio': 'First-Order Logic'
}

print("="*100)
print("COMPLETE BENCHMARK SPREAD")
print("="*100)
print()

# Collect benchmark data
benchmarks = []

for benchmark_name in CORE_BENCHMARKS:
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
        'total': train_count + test_count
    })

# Sort by train size descending
benchmarks.sort(key=lambda x: x['train'], reverse=True)

# Calculate totals
total_train = sum(b['train'] for b in benchmarks)
total_test = sum(b['test'] for b in benchmarks)
total_all = total_train + total_test

print(f"{'#':<4} {'Benchmark':<20} {'Domain':<25} {'Train':<10} {'Test':<10} {'Total':<10} {'% of Train'}")
print("-"*100)

for i, b in enumerate(benchmarks, 1):
    pct_train = 100 * b['train'] / total_train

    # Visual bar
    bar_length = int(pct_train / 2)  # Scale to 50 chars max
    bar = "█" * bar_length

    print(f"{i:<4} {b['name']:<20} {b['domain']:<25} {b['train']:<10} {b['test']:<10} {b['total']:<10} {pct_train:>5.1f}%")
    print(f"     {bar}")

print("-"*100)
print(f"{'':>4} {'TOTAL':<20} {'':25} {total_train:<10} {total_test:<10} {total_all:<10} 100.0%")

# Show the problem
print()
print("="*100)
print("THE ETHICS PROBLEM")
print("="*100)
print()
print(f"Ethics contains {100 * benchmarks[0]['train'] / total_train:.1f}% of all training data!")
print()
print("If we use SIZE-WEIGHTED sampling:")
print(f"  → Ethics gets {100 * benchmarks[0]['train'] / total_train:.1f}% of training batches")
print("  → This is essentially 'Ethics training with 7 side tasks'")
print("  → Won't see multi-domain neuron organization clearly")
print()
print("If we use UNIFORM sampling (12.5% per domain):")
print(f"  → Ethics gets 12.5% of batches but has {benchmarks[0]['train']} examples")
print(f"  → Each Ethics example seen ~1.3x on average")
print()
for b in benchmarks[1:]:
    coverage = (0.125 * 160000) / b['train']  # 5000 iters * 32 batch * 0.125
    print(f"  → {b['name']:<20} Each example seen ~{coverage:.1f}x on average")

print()
print("="*100)
print("VISUAL COMPARISON")
print("="*100)
print()
print("Dataset sizes visualized (each █ = 200 examples):")
print()

for b in benchmarks:
    blocks = b['train'] // 200
    bar = "█" * blocks
    print(f"{b['name']:<20} ({b['train']:>5}) {bar}")

print()
print("With UNIFORM sampling, each domain gets same number of batches:")
print()
for b in benchmarks:
    bar = "█" * 40  # All equal at 12.5% = 40 chars out of 320
    print(f"{b['name']:<20} (12.5%) {bar}")

print()
print("="*100)
print("SUMMARY")
print("="*100)
print()
print(f"Total benchmarks: {len(benchmarks)}")
print(f"Total train examples: {total_train:,}")
print(f"Total test examples: {total_test:,}")
print()
print(f"Largest benchmark: {benchmarks[0]['name']} ({benchmarks[0]['train']} examples)")
print(f"Smallest benchmark: {benchmarks[-1]['name']} ({benchmarks[-1]['train']} examples)")
print(f"Size ratio: {benchmarks[0]['train'] / benchmarks[-1]['train']:.1f}x difference")
print()
