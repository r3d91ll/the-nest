#!/usr/bin/env python3
"""
Benchmark Results Comparison

Compare baseline and reward-based benchmark results to analyze post-training learning ability.

Usage:
    python compare_results.py results/baseline_20251102 results/reward_20251102
    python compare_results.py --baseline results/baseline --reward results/reward --output comparison.json
"""

import sys
import json
import argparse
from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt


def load_results(results_dir: Path) -> Dict:
    """Load results from directory."""
    summary_file = results_dir / "summary.json"
    results_file = results_dir / "results.json"

    if not summary_file.exists():
        raise FileNotFoundError(f"Summary not found: {summary_file}")

    with open(summary_file) as f:
        summary = json.load(f)

    results = None
    if results_file.exists():
        with open(results_file) as f:
            results = json.load(f)

    return {'summary': summary, 'details': results}


def compare_benchmarks(baseline: Dict, reward: Dict) -> Dict:
    """Compare baseline and reward results."""
    comparison = {
        'baseline_checkpoint': baseline['summary']['checkpoint'],
        'reward_checkpoint': reward['summary']['checkpoint'],
        'benchmarks': {}
    }

    baseline_benchmarks = baseline['summary'].get('benchmarks', {})
    reward_benchmarks = reward['summary'].get('benchmarks', {})

    for benchmark_name in baseline_benchmarks.keys():
        if benchmark_name not in reward_benchmarks:
            continue

        bl = baseline_benchmarks[benchmark_name]
        rw = reward_benchmarks[benchmark_name]

        # For reward results, we have both baseline_accuracy and reward_accuracy
        # For baseline-only results, we just have accuracy
        baseline_acc = bl.get('accuracy', bl.get('baseline_accuracy', 0.0))
        reward_acc = rw.get('reward_accuracy', rw.get('accuracy', 0.0))

        improvement = reward_acc - baseline_acc

        comparison['benchmarks'][benchmark_name] = {
            'baseline_accuracy': baseline_acc,
            'reward_accuracy': reward_acc,
            'improvement': improvement,
            'improvement_percent': improvement * 100,
            'baseline_correct': bl.get('correct', bl.get('baseline_correct', 0)),
            'reward_correct': rw.get('reward_correct', rw.get('correct', 0)),
            'total': bl.get('total', 0)
        }

    return comparison


def plot_comparison(comparison: Dict, output_file: Path):
    """Create visualization of comparison."""
    benchmarks = list(comparison['benchmarks'].keys())
    baseline_accs = [comparison['benchmarks'][b]['baseline_accuracy'] * 100 for b in benchmarks]
    reward_accs = [comparison['benchmarks'][b]['reward_accuracy'] * 100 for b in benchmarks]
    improvements = [comparison['benchmarks'][b]['improvement'] * 100 for b in benchmarks]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Plot 1: Accuracy comparison
    x = range(len(benchmarks))
    width = 0.35

    axes[0].bar([i - width/2 for i in x], baseline_accs, width, label='Baseline', alpha=0.8)
    axes[0].bar([i + width/2 for i in x], reward_accs, width, label='With Rewards', alpha=0.8)
    axes[0].set_xlabel('Benchmark')
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].set_title('Baseline vs Reward-Based Accuracy')
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([b.upper() for b in benchmarks])
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)

    # Plot 2: Improvement
    colors = ['green' if imp > 0 else 'red' for imp in improvements]
    axes[1].bar(x, improvements, color=colors, alpha=0.8)
    axes[1].axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    axes[1].set_xlabel('Benchmark')
    axes[1].set_ylabel('Improvement (%)')
    axes[1].set_title('Post-Training Learning (Reward - Baseline)')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([b.upper() for b in benchmarks])
    axes[1].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"📊 Saved comparison plot: {output_file}")


def print_comparison_table(comparison: Dict):
    """Print formatted comparison table."""
    print(f"\n{'='*90}")
    print("BENCHMARK COMPARISON")
    print(f"{'='*90}")
    print(f"Baseline Checkpoint: {Path(comparison['baseline_checkpoint']).name}")
    print(f"Reward Checkpoint:   {Path(comparison['reward_checkpoint']).name}")
    print(f"{'='*90}\n")

    print(f"{'Benchmark':12s} | {'Baseline':>10s} | {'Reward':>10s} | {'Improvement':>12s} | {'Correct (B/R/Total)':>20s}")
    print(f"{'-'*12}-+-{'-'*10}-+-{'-'*10}-+-{'-'*12}-+-{'-'*20}")

    for benchmark_name, metrics in comparison['benchmarks'].items():
        baseline_pct = metrics['baseline_accuracy'] * 100
        reward_pct = metrics['reward_accuracy'] * 100
        improvement_pct = metrics['improvement_percent']
        correct_str = f"{metrics['baseline_correct']}/{metrics['reward_correct']}/{metrics['total']}"

        improvement_str = f"{improvement_pct:+11.2f}%"
        if improvement_pct > 0:
            improvement_str = f"\033[92m{improvement_str}\033[0m"  # Green
        elif improvement_pct < 0:
            improvement_str = f"\033[91m{improvement_str}\033[0m"  # Red

        print(f"{benchmark_name.upper():12s} | {baseline_pct:9.2f}% | {reward_pct:9.2f}% | {improvement_str} | {correct_str:>20s}")

    print(f"{'='*90}\n")

    # Overall stats
    total_baseline = sum(m['baseline_correct'] for m in comparison['benchmarks'].values())
    total_reward = sum(m['reward_correct'] for m in comparison['benchmarks'].values())
    total_problems = sum(m['total'] for m in comparison['benchmarks'].values())

    if total_problems > 0:
        overall_baseline = total_baseline / total_problems * 100
        overall_reward = total_reward / total_problems * 100
        overall_improvement = overall_reward - overall_baseline

        print(f"OVERALL:")
        print(f"  Baseline:    {overall_baseline:.2f}% ({total_baseline}/{total_problems})")
        print(f"  Reward:      {overall_reward:.2f}% ({total_reward}/{total_problems})")
        print(f"  Improvement: {overall_improvement:+.2f}%")
        print()

        # Interpretation
        print(f"INTERPRETATION:")
        if overall_improvement > 5:
            print(f"  ✓ Strong post-training learning ability!")
            print(f"    Model shows significant improvement ({overall_improvement:.1f}%) with reward signals.")
        elif overall_improvement > 1:
            print(f"  ✓ Moderate post-training learning ability.")
            print(f"    Model shows some improvement ({overall_improvement:.1f}%) with reward signals.")
        elif overall_improvement > -1:
            print(f"  ~ Minimal post-training learning.")
            print(f"    Model shows little change ({overall_improvement:.1f}%) with reward signals.")
        else:
            print(f"  ⚠ Negative learning signal.")
            print(f"    Model performance degraded ({overall_improvement:.1f}%) with reward updates.")
            print(f"    This may indicate overfitting to rewards or catastrophic forgetting.")


def main():
    parser = argparse.ArgumentParser(description='Compare baseline and reward benchmark results')
    parser.add_argument('baseline', type=str, nargs='?',
                        help='Baseline results directory')
    parser.add_argument('reward', type=str, nargs='?',
                        help='Reward results directory')
    parser.add_argument('--baseline', dest='baseline_alt', type=str,
                        help='Baseline results directory (alternative syntax)')
    parser.add_argument('--reward', dest='reward_alt', type=str,
                        help='Reward results directory (alternative syntax)')
    parser.add_argument('--output', type=str, default='comparison',
                        help='Output filename prefix (default: comparison)')
    args = parser.parse_args()

    # Handle both positional and named arguments
    baseline_dir = Path(args.baseline or args.baseline_alt)
    reward_dir = Path(args.reward or args.reward_alt)

    if not baseline_dir or not reward_dir:
        parser.print_help()
        return

    if not baseline_dir.exists():
        print(f"❌ Baseline results not found: {baseline_dir}")
        return

    if not reward_dir.exists():
        print(f"❌ Reward results not found: {reward_dir}")
        return

    # Load results
    print(f"📂 Loading baseline results from: {baseline_dir}")
    baseline = load_results(baseline_dir)

    print(f"📂 Loading reward results from: {reward_dir}")
    reward = load_results(reward_dir)

    # Compare
    comparison = compare_benchmarks(baseline, reward)

    # Print table
    print_comparison_table(comparison)

    # Save comparison
    output_json = Path(args.output).with_suffix('.json')
    with open(output_json, 'w') as f:
        json.dump(comparison, f, indent=2)
    print(f"💾 Saved comparison: {output_json}")

    # Create visualization
    output_plot = Path(args.output).with_suffix('.png')
    try:
        plot_comparison(comparison, output_plot)
    except Exception as e:
        print(f"⚠️  Could not create plot: {e}")


if __name__ == "__main__":
    main()
