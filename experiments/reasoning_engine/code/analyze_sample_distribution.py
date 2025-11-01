"""
Analyze sample distribution across multi-domain benchmarks

Shows:
1. Raw benchmark sizes
2. Uniform sampling behavior
3. How many times each benchmark example will be seen during training
4. Whether we need weighted sampling instead
"""

from multi_domain_dataloader import create_multi_domain_loader
from pathlib import Path

PROCESSED_DIR = Path("experiments/reasoning_engine/data/processed")

print("="*80)
print("MULTI-DOMAIN SAMPLE DISTRIBUTION ANALYSIS")
print("="*80)

# Load train dataset
train_dataset, _, _ = create_multi_domain_loader(split='train', batch_size=32, block_size=256, seed=42)

# Get benchmark sizes
benchmarks = train_dataset.benchmarks
total_examples = sum(len(problems) for problems in benchmarks.values())

print(f"\n📊 BENCHMARK SIZES")
print("="*80)
print(f"{'Benchmark':<20} {'Examples':<10} {'% of Total':<12} {'Domain'}")
print("-"*80)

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

sorted_benchmarks = sorted(benchmarks.items(), key=lambda x: len(x[1]), reverse=True)

for name, problems in sorted_benchmarks:
    count = len(problems)
    pct = 100 * count / total_examples
    domain = domains_map.get(name, 'Unknown')
    print(f"{name:<20} {count:<10} {pct:>5.2f}%       {domain}")

print("-"*80)
print(f"{'TOTAL':<20} {total_examples:<10} 100.00%")

# Analyze uniform sampling behavior
print(f"\n\n🎲 UNIFORM SAMPLING BEHAVIOR")
print("="*80)

# In uniform sampling, each benchmark has equal probability of being selected
# regardless of its size
num_benchmarks = len(benchmarks)
prob_per_benchmark = 1.0 / num_benchmarks

print(f"Number of benchmarks: {num_benchmarks}")
print(f"Probability per benchmark: {prob_per_benchmark:.4f} ({prob_per_benchmark*100:.2f}%)")

print(f"\n{'Benchmark':<20} {'Size':<8} {'Expected %':<12} {'Expected Samples':<18} {'Coverage'}")
print("-"*80)

# Simulate 5000 iterations with batch size 32
training_iterations = 5000
batch_size = 32
total_samples = training_iterations * batch_size  # 160,000 total samples

for name, problems in sorted_benchmarks:
    count = len(problems)

    # With uniform sampling, each benchmark gets prob_per_benchmark of samples
    expected_samples = total_samples * prob_per_benchmark

    # How many times will each example be seen on average?
    coverage = expected_samples / count if count > 0 else 0

    print(f"{name:<20} {count:<8} {prob_per_benchmark*100:>5.2f}%       "
          f"{expected_samples:>10.0f}         {coverage:>5.1f}x")

print("-"*80)
print(f"{'TOTAL':<20} {total_examples:<8}              {total_samples:>10}         {total_samples/total_examples:>5.1f}x avg")

# Highlight the imbalance
print(f"\n\n⚠️  COVERAGE IMBALANCE")
print("="*80)

coverages = {}
for name, problems in benchmarks.items():
    count = len(problems)
    expected_samples = total_samples * prob_per_benchmark
    coverage = expected_samples / count
    coverages[name] = coverage

min_coverage_name = min(coverages, key=coverages.get)
max_coverage_name = max(coverages, key=coverages.get)

print(f"Most coverage:  {max_coverage_name:<20} {coverages[max_coverage_name]:>6.1f}x (small benchmark)")
print(f"Least coverage: {min_coverage_name:<20} {coverages[min_coverage_name]:>6.1f}x (large benchmark)")
print(f"Coverage ratio: {coverages[max_coverage_name] / coverages[min_coverage_name]:>6.1f}x difference")

# Weighted sampling alternative
print(f"\n\n📈 ALTERNATIVE: SIZE-WEIGHTED SAMPLING")
print("="*80)
print("If we sampled proportional to benchmark size instead:")
print()

print(f"{'Benchmark':<20} {'Size':<8} {'Natural %':<12} {'Expected Samples':<18} {'Coverage'}")
print("-"*80)

for name, problems in sorted_benchmarks:
    count = len(problems)
    natural_pct = count / total_examples
    expected_samples = total_samples * natural_pct
    coverage = expected_samples / count

    print(f"{name:<20} {count:<8} {natural_pct*100:>5.2f}%       "
          f"{expected_samples:>10.0f}         {coverage:>5.1f}x")

print()

# Recommendation
print("="*80)
print("RECOMMENDATION")
print("="*80)
print()
print("Uniform Sampling (current approach):")
print("  ✓ Each domain gets equal representation")
print("  ✓ Prevents large benchmarks (ethics) from dominating")
print("  ✓ Good for multi-domain primitive formation")
print("  ⚠ Small benchmarks (lsat) will be heavily overfit (~244x coverage)")
print("  ⚠ Large benchmarks (ethics) will be undersampled (~1.3x coverage)")
print()
print("Size-Weighted Sampling (alternative):")
print("  ✓ Each example seen roughly equally (8.5x coverage)")
print("  ✓ No overfitting on small benchmarks")
print("  ⚠ Ethics (84% of data) would dominate training")
print("  ⚠ May not learn multi-domain primitives as well")
print()
print("CHOICE:")
print("  For observing multi-domain neuron organization, UNIFORM sampling is")
print("  preferred despite the coverage imbalance. The goal is to see how neurons")
print("  organize across DIVERSE domains, not to achieve perfect data efficiency.")
print()
print("  However, we may want to CAP the coverage (e.g., max 10x per example)")
print("  to prevent extreme overfitting on small benchmarks.")
print()
