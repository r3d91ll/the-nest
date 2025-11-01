"""
Verify all 10 benchmarks and create comprehensive summary

Handles different format markers:
- MATH, ARC: "=== End ==="
- Others: "=== END PROBLEM ==="
"""

from pathlib import Path

PROCESSED_DIR = Path("experiments/reasoning_engine/data/processed")

print("="*80)
print("MULTI-DOMAIN REASONING ENGINE - BENCHMARK VERIFICATION")
print("="*80)

benchmarks = []

for benchmark_dir in sorted(PROCESSED_DIR.iterdir()):
    if not benchmark_dir.is_dir():
        continue

    train_file = benchmark_dir / "train.txt"
    test_file = benchmark_dir / "test.txt"

    if not (train_file.exists() and test_file.exists()):
        continue

    # Count problems based on format
    with open(train_file, 'r', encoding='utf-8', errors='ignore') as f:
        train_content = f.read()
    with open(test_file, 'r', encoding='utf-8', errors='ignore') as f:
        test_content = f.read()

    # Try different markers
    train_count = max(
        train_content.count("=== END PROBLEM ==="),
        train_content.count("=== End ===")
    )
    test_count = max(
        test_content.count("=== END PROBLEM ==="),
        test_content.count("=== End ===")
    )

    # If still 0, it's likely ARC with continuous format - estimate by file size
    if train_count == 0 and test_count == 0:
        # ARC has ~19 bytes per line, estimate problems
        train_lines = len([l for l in train_content.split('\n') if l.strip()])
        test_lines = len([l for l in test_content.split('\n') if l.strip()])

        # ARC problems have ~20-30 lines each (examples + input/output)
        train_count = train_lines // 25
        test_count = test_lines // 25

    benchmarks.append({
        'name': benchmark_dir.name,
        'train': train_count,
        'test': test_count,
        'train_size': len(train_content),
        'test_size': len(test_content)
    })

print(f"\n{'Benchmark':<20} {'Train':<10} {'Test':<10} {'Total':<10} {'Domain'}")
print("-" * 80)

# Domain descriptions
domains = {
    'gsm8k': 'Grade School Math',
    'MATH': 'Competition Math',
    'math': 'Competition Math',
    'arc': 'Abstract Reasoning',
    'mbpp': 'Python Programming',
    'ethics': 'Moral Reasoning',
    'logic_reasoning': 'Logical Reasoning',
    'lsat': 'Law School Reasoning',
    'folio': 'First-Order Logic',
    'apps': 'Advanced Programming',
    'reclor': 'Reading Comprehension',
    'humaneval': 'Code Generation',
    'prontoqa': 'Logic (deprecated)',
}

total_train = 0
total_test = 0

for b in benchmarks:
    domain = domains.get(b['name'], 'Unknown')
    print(f"{b['name']:<20} {b['train']:<10} {b['test']:<10} {b['train'] + b['test']:<10} {domain}")
    total_train += b['train']
    total_test += b['test']

print("-" * 80)
print(f"{'TOTAL':<20} {total_train:<10} {total_test:<10} {total_train + total_test:<10}")

print(f"\n✓ {len(benchmarks)} benchmarks prepared")
print(f"✓ Total training examples: {total_train:,}")
print(f"✓ Total testing examples: {total_test:,}")

# Identify core benchmarks (ignoring deprecated ones)
core_benchmarks = [b for b in benchmarks if b['name'] not in ['humaneval', 'prontoqa']]
core_count = len(core_benchmarks)
core_train = sum(b['train'] for b in core_benchmarks)

if core_count >= 8:
    print(f"\n{'='*80}")
    print(f"🎉 {core_count} DIVERSE BENCHMARKS READY FOR MULTI-DOMAIN TRAINING!")
    print("="*80)

    print("\n📊 Domain Coverage:")
    categories = {
        'Mathematical Reasoning': ['gsm8k', 'MATH', 'math'],
        'Abstract Reasoning': ['arc'],
        'Programming': ['mbpp', 'apps'],
        'Ethics & Morality': ['ethics'],
        'Logical Reasoning': ['logic_reasoning', 'lsat', 'folio', 'reclor'],
    }

    for category, names in categories.items():
        count = sum(1 for b in core_benchmarks if b['name'] in names)
        if count > 0:
            print(f"  {category}: {count} benchmark(s)")

    print(f"\n📈 Training Strategy:")
    print(f"  • 20/80 train/test split for out-of-distribution evaluation")
    print(f"  • Uniform sampling across all {core_count} domains")
    print(f"  • Native format preservation (LaTeX, Python, grids, text)")
    print(f"  • Train to convergence (~5K iterations based on MATH findings)")
    print(f"  • Monitor layer activation patterns throughout training")

    print(f"\n🔬 Research Questions:")
    print(f"  1. How do neurons self-organize across diverse domains?")
    print(f"  2. Which layers specialize for different reasoning types?")
    print(f"  3. Do mathematical and logical reasoning share primitives?")
    print(f"  4. How does training depth affect layer specialization?")

    print(f"\n{'='*80}")
    print(f"READY TO BEGIN MULTI-DOMAIN TRAINING EXPERIMENT")
    print("="*80)

else:
    print(f"\n⚠ Warning: Only {core_count} core benchmarks (need at least 8)")

# Save summary
summary_path = Path("experiments/reasoning_engine/BENCHMARK_SUMMARY.md")
with open(summary_path, 'w') as f:
    f.write("# Multi-Domain Reasoning Engine - Benchmark Summary\n\n")
    f.write(f"**Total Benchmarks**: {len(benchmarks)}\n")
    f.write(f"**Core Benchmarks**: {core_count} (excluding deprecated)\n")
    f.write(f"**Total Training Examples**: {total_train:,}\n")
    f.write(f"**Total Testing Examples**: {total_test:,}\n\n")

    f.write("## Benchmark Details\n\n")
    f.write("| Benchmark | Train | Test | Total | Domain |\n")
    f.write("|-----------|-------|------|-------|--------|\n")

    for b in benchmarks:
        domain = domains.get(b['name'], 'Unknown')
        deprecated = " (deprecated)" if b['name'] in ['humaneval', 'prontoqa'] else ""
        f.write(f"| {b['name']} | {b['train']} | {b['test']} | {b['train'] + b['test']} | {domain}{deprecated} |\n")

    f.write("\n## Domain Coverage\n\n")
    f.write("### Mathematical Reasoning\n")
    f.write("- GSM8K: Grade school math word problems\n")
    f.write("- MATH: Competition-level mathematics (LaTeX format)\n\n")

    f.write("### Abstract Reasoning\n")
    f.write("- ARC: Visual pattern recognition (grid format)\n\n")

    f.write("### Programming\n")
    f.write("- MBPP: Python programming problems with tests\n")
    f.write("- APPS: Advanced programming (introductory + interview levels)\n\n")

    f.write("### Ethical Reasoning\n")
    f.write("- ETHICS: Moral decision-making scenarios\n\n")

    f.write("### Logical Reasoning\n")
    f.write("- Logic Reasoning: Synthetic syllogisms and conditionals\n")
    f.write("- LSAT: Law school analytical reasoning\n")
    f.write("- FOLIO: First-order logic in natural language\n\n")

    f.write("## Training Strategy\n\n")
    f.write("1. **Data Split**: 20% train / 80% test (out-of-distribution evaluation)\n")
    f.write("2. **Sampling**: Uniform sampling across all domains\n")
    f.write("3. **Format**: Preserve native formats (LaTeX, Python, grids, text)\n")
    f.write("4. **Convergence**: Train to full convergence (~5K iterations)\n")
    f.write("5. **Monitoring**: Track layer activation patterns throughout\n\n")

    f.write("## Research Questions\n\n")
    f.write("1. How do neurons self-organize across diverse domains?\n")
    f.write("2. Which layers specialize for different reasoning types?\n")
    f.write("3. Do mathematical and logical reasoning share primitives?\n")
    f.write("4. How does training depth affect layer specialization?\n")
    f.write("5. Can we observe multi-domain primitive formation?\n\n")

    f.write("## Next Steps\n\n")
    f.write("1. Build mixed dataloader with uniform sampling\n")
    f.write("2. Implement training script with layer monitoring\n")
    f.write("3. Train BDH model to convergence\n")
    f.write("4. Analyze layer specialization patterns\n")
    f.write("5. Compare to single-domain models (Shakespeare, ARC, MATH)\n")

print(f"\n📄 Summary saved to: {summary_path}")
