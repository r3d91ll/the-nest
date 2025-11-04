#!/usr/bin/env python3
"""
Reward-Based Benchmark Runner

Evaluates BDH model checkpoints WITH reward signals to test post-training learning ability.
Tests the model's plasticity and ability to adapt through reward feedback.

Usage:
    python run_with_rewards.py --checkpoint path/to/model.pt --benchmark all --reward-iterations 100
"""

import sys
import os
import json
import time
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional

# Add BDH root to path
BDH_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(BDH_ROOT))

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from bdh import BDHConfig
from src.models.bdh_instrumented import InstrumentedBDH

# Import benchmark loaders from baseline script
from run_baseline import ARCBenchmark, GSM8KBenchmark, MATHBenchmark


# ============================================================================
# REWARD-BASED EVALUATOR
# ============================================================================

class RewardEvaluator:
    """Evaluate model with reward-based learning."""

    def __init__(self, checkpoint_path: Path, device: str = 'cuda:0',
                 learning_rate: float = 1e-4, reward_scale: float = 1.0):
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.learning_rate = learning_rate
        self.reward_scale = reward_scale
        self.model = None
        self.optimizer = None
        self._load_model()

    def _load_model(self):
        """Load BDH model from checkpoint."""
        print(f"📦 Loading model from {self.checkpoint_path.name}...")

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

        # Extract config
        if 'config' in checkpoint:
            config_dict = checkpoint['config']
            model_cfg = config_dict.get('model', {})
            config = BDHConfig(
                vocab_size=model_cfg.get('vocab_size', 256),
                n_embd=model_cfg.get('n_embd', 1024),
                n_layer=model_cfg.get('n_layer', 16),
                n_head=model_cfg.get('n_head', 16),
            )
        else:
            config = BDHConfig(
                vocab_size=256,
                n_embd=1024,
                n_layer=16,
                n_head=16,
            )

        self.model = InstrumentedBDH(config)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)

        # Create optimizer for reward-based updates
        self.optimizer = optim.AdamW(self.model.parameters(), lr=self.learning_rate)

        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"  ✓ Loaded model: {n_params:,} parameters")
        print(f"  ✓ Learning rate: {self.learning_rate}")
        print(f"  ✓ Reward scale: {self.reward_scale}")

    def generate(self, prompt: str, max_length: int = 256, temperature: float = 0.7) -> Tuple[str, torch.Tensor]:
        """Generate text and return logits for reward signal."""
        # Encode prompt
        input_ids = torch.tensor([ord(c) % 256 for c in prompt], dtype=torch.long)
        input_ids = input_ids.unsqueeze(0).to(self.device)

        # Limit input length
        if input_ids.shape[1] > 256:
            input_ids = input_ids[:, -256:]

        generated = input_ids
        all_logits = []

        # Track gradients during generation for reward updates
        for _ in range(max_length):
            # Get predictions (with gradients)
            logits, _ = self.model(generated[:, -256:])
            all_logits.append(logits[:, -1, :].clone())

            # Sample next token
            next_token_logits = logits[:, -1, :] / temperature
            probs = torch.softmax(next_token_logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)

            # Append to sequence
            generated = torch.cat([generated, next_token], dim=1)

            # Stop at newline
            if next_token.item() == ord('\n'):
                break

        # Decode
        output_ids = generated[0].cpu().tolist()[len(input_ids[0]):]
        output = ''.join([chr(id % 256) for id in output_ids])

        # Stack logits for reward signal
        logits_tensor = torch.stack(all_logits) if all_logits else torch.zeros(1, 256).to(self.device)

        return output, logits_tensor

    def apply_reward(self, logits_tensor: torch.Tensor, reward: float):
        """Apply reward signal to update model."""
        # Simple reward-weighted loss
        # Positive reward strengthens current predictions, negative weakens them
        reward_scaled = reward * self.reward_scale

        # Policy gradient-style update: maximize log probability of good actions
        loss = -reward_scaled * logits_tensor.mean()

        # Backward pass
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    def evaluate_with_rewards(self, benchmark, reward_iterations: int = 100,
                             max_samples: Optional[int] = None,
                             metrics_file: Optional[Path] = None) -> Dict:
        """Evaluate model with reward-based learning and real-time metrics logging."""
        problems = benchmark.problems[:max_samples] if max_samples else benchmark.problems

        if not problems:
            return {
                'total': 0,
                'baseline_correct': 0,
                'reward_correct': 0,
                'baseline_accuracy': 0.0,
                'reward_accuracy': 0.0,
                'improvement': 0.0,
                'results': []
            }

        print(f"\n📊 Evaluating {len(problems)} problems with rewards...")
        print(f"   Reward iterations per problem: {reward_iterations}")

        # Initialize metrics file
        if metrics_file:
            metrics_file.parent.mkdir(parents=True, exist_ok=True)
            # Clear existing file if it exists
            if metrics_file.exists():
                metrics_file.unlink()
            # Create empty file
            metrics_file.touch()
            print(f"  📝 Logging metrics to: {metrics_file.name}")

        results = []
        baseline_correct = 0
        reward_correct = 0

        for prob_idx, problem in enumerate(problems):
            # Format problem
            prompt = benchmark.format_problem(problem)

            # 1. BASELINE: Generate without rewards (eval mode)
            self.model.eval()
            with torch.no_grad():
                baseline_pred = self.generate(prompt, max_length=256)[0]
            baseline_is_correct = benchmark.check_answer(problem, baseline_pred)
            if baseline_is_correct:
                baseline_correct += 1

            # 2. REWARD LEARNING: Apply reward signals and re-evaluate
            self.model.train()
            learning_curve = []

            for iter_num in range(reward_iterations):
                # Generate with gradients
                pred, logits = self.generate(prompt, max_length=256)

                # Check if correct
                is_correct = benchmark.check_answer(problem, pred)

                # Assign reward
                reward = 1.0 if is_correct else -0.5

                # Apply reward signal
                loss = self.apply_reward(logits, reward)

                # Track learning curve
                learning_curve.append({
                    'iteration': iter_num,
                    'correct': is_correct,
                    'reward': reward,
                    'loss': loss
                })

                # Early stopping if consistently correct
                if iter_num >= 10:
                    recent_correct = [lc['correct'] for lc in learning_curve[-10:]]
                    if all(recent_correct):
                        break

            # 3. FINAL EVALUATION: Test after reward learning (eval mode)
            self.model.eval()
            with torch.no_grad():
                final_pred = self.generate(prompt, max_length=256)[0]
            final_is_correct = benchmark.check_answer(problem, final_pred)
            if final_is_correct:
                reward_correct += 1

            # Store result
            result = {
                'id': problem['id'],
                'type': problem['type'],
                'baseline_correct': baseline_is_correct,
                'reward_correct': final_is_correct,
                'improved': final_is_correct and not baseline_is_correct,
                'learning_curve': learning_curve,
                'baseline_prediction': baseline_pred[:100] + '...' if len(baseline_pred) > 100 else baseline_pred,
                'final_prediction': final_pred[:100] + '...' if len(final_pred) > 100 else final_pred,
                'timestamp': time.time(),
                'index': prob_idx,
                'cumulative_baseline_accuracy': baseline_correct / (prob_idx + 1),
                'cumulative_reward_accuracy': reward_correct / (prob_idx + 1),
                'cumulative_improvement': (reward_correct - baseline_correct) / (prob_idx + 1)
            }
            results.append(result)

            # Log to metrics file in real-time
            if metrics_file:
                # For dashboard compatibility, also log as single metric with 'correct' field
                dashboard_metric = {
                    'id': result['id'],
                    'type': result['type'],
                    'correct': final_is_correct,  # Use reward result for dashboard
                    'baseline_correct': baseline_is_correct,
                    'reward_correct': final_is_correct,
                    'improved': result['improved'],
                    'inference_time': sum(lc.get('loss', 0) for lc in learning_curve) / len(learning_curve) if learning_curve else 0,
                    'timestamp': result['timestamp'],
                    'index': result['index'],
                    'cumulative_accuracy': result['cumulative_reward_accuracy']
                }
                with open(metrics_file, 'a') as f:
                    json.dump(dashboard_metric, f)
                    f.write('\n')

            # Progress
            if (prob_idx + 1) % 5 == 0 or prob_idx == 0:
                baseline_acc = baseline_correct / (prob_idx + 1) * 100
                reward_acc = reward_correct / (prob_idx + 1) * 100
                delta = reward_acc - baseline_acc
                print(f"  Progress: {prob_idx + 1}/{len(problems)} | "
                      f"Baseline: {baseline_acc:.1f}% | "
                      f"Reward: {reward_acc:.1f}% | "
                      f"Δ: {delta:+.1f}%", end='\r')

        baseline_accuracy = baseline_correct / len(problems) if problems else 0.0
        reward_accuracy = reward_correct / len(problems) if problems else 0.0
        improvement = reward_accuracy - baseline_accuracy

        print(f"\n  ✓ Baseline Accuracy: {baseline_accuracy * 100:.2f}% ({baseline_correct}/{len(problems)})")
        print(f"  ✓ Reward Accuracy: {reward_accuracy * 100:.2f}% ({reward_correct}/{len(problems)})")
        print(f"  ✓ Improvement: {improvement * 100:+.2f}%")

        return {
            'total': len(problems),
            'baseline_correct': baseline_correct,
            'reward_correct': reward_correct,
            'baseline_accuracy': baseline_accuracy,
            'reward_accuracy': reward_accuracy,
            'improvement': improvement,
            'results': results
        }


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Run reward-based benchmark evaluation')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint (.pt file)')
    parser.add_argument('--benchmark', type=str, default='all',
                        choices=['arc', 'gsm8k', 'math', 'all'],
                        help='Which benchmark to run')
    parser.add_argument('--reward-iterations', type=int, default=100,
                        help='Number of reward update iterations per problem')
    parser.add_argument('--learning-rate', type=float, default=1e-4,
                        help='Learning rate for reward updates')
    parser.add_argument('--reward-scale', type=float, default=1.0,
                        help='Scale of reward signal')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Maximum number of samples to evaluate')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device to use')
    parser.add_argument('--output', type=str, default=None,
                        help='Output directory for results')
    args = parser.parse_args()

    # Setup paths
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"❌ Checkpoint not found: {checkpoint_path}")
        return

    benchmarks_dir = Path(__file__).parent.parent

    # Output directory
    if args.output:
        output_dir = Path(args.output)
    else:
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        output_dir = benchmarks_dir / "results" / f"reward_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*80}")
    print("REWARD-BASED BENCHMARK EVALUATION")
    print(f"{'='*80}")
    print(f"Checkpoint: {checkpoint_path.name}")
    print(f"Benchmark: {args.benchmark}")
    print(f"Reward iterations: {args.reward_iterations}")
    print(f"Learning rate: {args.learning_rate}")
    print(f"Device: {args.device}")
    print(f"Output: {output_dir}")
    print(f"{'='*80}\n")

    # Load model
    evaluator = RewardEvaluator(
        checkpoint_path,
        device=args.device,
        learning_rate=args.learning_rate,
        reward_scale=args.reward_scale
    )

    # Load benchmarks
    benchmarks = {}
    if args.benchmark in ['arc', 'all']:
        benchmarks['arc'] = ARCBenchmark(benchmarks_dir)
    if args.benchmark in ['gsm8k', 'all']:
        benchmarks['gsm8k'] = GSM8KBenchmark(benchmarks_dir)
    if args.benchmark in ['math', 'all']:
        benchmarks['math'] = MATHBenchmark(benchmarks_dir)

    # Run evaluations
    all_results = {}
    summary = {
        'checkpoint': str(checkpoint_path),
        'timestamp': datetime.now().isoformat(),
        'device': args.device,
        'reward_iterations': args.reward_iterations,
        'learning_rate': args.learning_rate,
        'benchmarks': {}
    }

    # Create metrics file for real-time dashboard
    metrics_file = output_dir / "metrics.jsonl"

    for name, benchmark in benchmarks.items():
        print(f"\n{'='*80}")
        print(f"Running {name.upper()} Benchmark with Rewards")
        print(f"{'='*80}")

        results = evaluator.evaluate_with_rewards(
            benchmark,
            reward_iterations=args.reward_iterations,
            max_samples=args.max_samples,
            metrics_file=metrics_file
        )
        all_results[name] = results

        summary['benchmarks'][name] = {
            'total': results['total'],
            'baseline_correct': results['baseline_correct'],
            'reward_correct': results['reward_correct'],
            'baseline_accuracy': results['baseline_accuracy'],
            'reward_accuracy': results['reward_accuracy'],
            'improvement': results['improvement']
        }

    # Save results
    results_file = output_dir / "results.json"
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    print(f"\n💾 Detailed results: {results_file}")

    summary_file = output_dir / "summary.json"
    with open(summary_file, 'w') as f:
        json.dump(summary, f, indent=2)
    print(f"💾 Summary: {summary_file}")

    # Print summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"{'Benchmark':10s} | {'Baseline':>12s} | {'Reward':>12s} | {'Improvement':>12s}")
    print(f"{'-'*10}-+-{'-'*12}-+-{'-'*12}-+-{'-'*12}")
    for name, metrics in summary['benchmarks'].items():
        baseline_pct = metrics['baseline_accuracy'] * 100
        reward_pct = metrics['reward_accuracy'] * 100
        improvement_pct = metrics['improvement'] * 100
        print(f"{name.upper():10s} | {baseline_pct:11.2f}% | {reward_pct:11.2f}% | {improvement_pct:+11.2f}%")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
