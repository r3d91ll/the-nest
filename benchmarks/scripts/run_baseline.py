#!/usr/bin/env python3
"""
Baseline Benchmark Runner

Evaluates BDH model checkpoints on standard benchmarks WITHOUT reward signals.
Tests zero-shot performance after training.

Usage:
    python run_baseline.py --checkpoint path/to/model.pt --benchmark all
    python run_baseline.py --checkpoint path/to/model.pt --benchmark gsm8k --max-samples 100
"""

import sys
import os
import json
import time
import argparse
import re
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional

# Add BDH root to path
BDH_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(BDH_ROOT))

import torch
import torch.nn as nn
import numpy as np

from bdh import BDHConfig
from src.models.bdh_instrumented import InstrumentedBDH


# ============================================================================
# BENCHMARK LOADERS
# ============================================================================

class ARCBenchmark:
    """Load and evaluate ARC-AGI puzzles."""

    def __init__(self, data_dir: Path):
        self.data_dir = data_dir / "arc" / "evaluation"
        self.problems = []
        self._load_problems()

    def _load_problems(self):
        """Load ARC puzzle files."""
        if not self.data_dir.exists():
            print(f"⚠️  ARC data not found: {self.data_dir}")
            return

        for puzzle_file in sorted(self.data_dir.glob("*.json")):
            with open(puzzle_file) as f:
                data = json.load(f)
                self.problems.append({
                    'id': puzzle_file.stem,
                    'train': data.get('train', []),
                    'test': data.get('test', []),
                    'type': 'arc'
                })

    def format_problem(self, problem: Dict) -> str:
        """Format ARC problem as text for model input."""
        text_parts = [f"ARC Puzzle {problem['id']}:"]

        for idx, example in enumerate(problem['train']):
            input_grid = example['input']
            output_grid = example['output']

            input_str = '|'.join([''.join(map(str, row)) for row in input_grid])
            output_str = '|'.join([''.join(map(str, row)) for row in output_grid])

            text_parts.append(f"Example {idx + 1}:")
            text_parts.append(f"Input: {input_str}")
            text_parts.append(f"Output: {output_str}")

        # Add test case prompt
        if problem['test']:
            test_input = problem['test'][0]['input']
            test_str = '|'.join([''.join(map(str, row)) for row in test_input])
            text_parts.append(f"Test Input: {test_str}")
            text_parts.append("Predict Output:")

        return '\n'.join(text_parts)

    def check_answer(self, problem: Dict, prediction: str) -> bool:
        """Check if prediction matches expected output."""
        if not problem['test'] or not problem['test'][0].get('output'):
            return False

        expected = problem['test'][0]['output']
        expected_str = '|'.join([''.join(map(str, row)) for row in expected])

        # Simple string match (can be made more sophisticated)
        return expected_str in prediction


class GSM8KBenchmark:
    """Load and evaluate GSM8K math problems."""

    def __init__(self, data_dir: Path):
        self.data_file = data_dir / "gsm8k" / "test.txt"
        self.problems = []
        self._load_problems()

    def _load_problems(self):
        """Load GSM8K problems from text file."""
        if not self.data_file.exists():
            print(f"⚠️  GSM8K data not found: {self.data_file}")
            return

        with open(self.data_file) as f:
            for line_num, line in enumerate(f):
                line = line.strip()
                if not line:
                    continue

                try:
                    data = json.loads(line)
                    self.problems.append({
                        'id': f"gsm8k_{line_num}",
                        'question': data.get('question', ''),
                        'answer': data.get('answer', ''),
                        'type': 'gsm8k'
                    })
                except json.JSONDecodeError:
                    # Some files may have plain text format
                    if '####' in line:
                        parts = line.split('####')
                        question = parts[0].strip()
                        answer = parts[1].strip() if len(parts) > 1 else ''
                        self.problems.append({
                            'id': f"gsm8k_{line_num}",
                            'question': question,
                            'answer': answer,
                            'type': 'gsm8k'
                        })

    def format_problem(self, problem: Dict) -> str:
        """Format GSM8K problem as text."""
        return f"Problem: {problem['question']}\nAnswer:"

    def check_answer(self, problem: Dict, prediction: str) -> bool:
        """Check if prediction contains correct answer."""
        expected = problem['answer'].strip()

        # Extract numerical answer
        import re
        expected_nums = re.findall(r'-?\d+\.?\d*', expected)
        pred_nums = re.findall(r'-?\d+\.?\d*', prediction)

        if not expected_nums or not pred_nums:
            return False

        # Compare last number (usually the final answer)
        try:
            expected_val = float(expected_nums[-1])
            pred_val = float(pred_nums[-1])
            return abs(expected_val - pred_val) < 0.01
        except (ValueError, IndexError):
            return False


class MATHBenchmark:
    """Load and evaluate MATH competition problems."""

    def __init__(self, data_dir: Path):
        self.data_file = data_dir / "math" / "test.txt"
        self.problems = []
        self._load_problems()

    def _load_problems(self):
        """Load MATH problems from text file."""
        if not self.data_file.exists():
            print(f"⚠️  MATH data not found: {self.data_file}")
            return

        with open(self.data_file) as f:
            content = f.read()

        # Parse structured text format: === Problem N === ... === End ===
        problems_raw = content.split('=== Problem')

        for prob_text in problems_raw[1:]:  # Skip first empty split
            try:
                # Extract problem number
                prob_num = prob_text.split('===')[0].strip()

                # Extract level and type
                if 'Level:' in prob_text:
                    level_line = [l for l in prob_text.split('\n') if 'Level:' in l][0]
                    level = level_line.split('Level:')[1].split('|')[0].strip()
                else:
                    level = 'unknown'

                # Extract problem text (between header and "--- Solution ---")
                if '--- Solution ---' in prob_text:
                    parts = prob_text.split('--- Solution ---')
                    problem_text = parts[0].split('\n', 2)[2].strip()  # Skip header lines
                    solution_text = parts[1].split('=== End ===')[0].strip()
                else:
                    continue

                # Extract answer (usually in \boxed{} or at end)
                answer = ''
                if '\\boxed{' in solution_text:
                    import re
                    boxed_match = re.search(r'\\boxed\{([^}]+)\}', solution_text)
                    if boxed_match:
                        answer = boxed_match.group(1)

                self.problems.append({
                    'id': f"math_{prob_num}",
                    'problem': problem_text,
                    'solution': solution_text,
                    'answer': answer,
                    'level': level,
                    'type': 'math'
                })
            except Exception:
                continue

    def format_problem(self, problem: Dict) -> str:
        """Format MATH problem as text."""
        return f"Problem: {problem['problem']}\nSolution:"

    def check_answer(self, problem: Dict, prediction: str) -> bool:
        """Check if prediction matches expected answer."""
        expected = problem.get('answer', '').strip()

        # MATH answers are often in LaTeX format, do string containment check
        if expected and expected in prediction:
            return True

        # Also try numerical comparison
        import re
        expected_nums = re.findall(r'-?\d+\.?\d*', expected)
        pred_nums = re.findall(r'-?\d+\.?\d*', prediction)

        if expected_nums and pred_nums:
            try:
                expected_val = float(expected_nums[-1])
                pred_val = float(pred_nums[-1])
                return abs(expected_val - pred_val) < 0.01
            except (ValueError, IndexError):
                pass

        return False


# ============================================================================
# MODEL EVALUATION
# ============================================================================

class BenchmarkEvaluator:
    """Evaluate BDH model on benchmarks."""

    def __init__(self, checkpoint_path: Path, device: str = 'cuda:0'):
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.model = None
        self._load_model()

    def _load_model(self):
        """Load BDH model from checkpoint."""
        print(f"📦 Loading model from {self.checkpoint_path.name}...")

        checkpoint = torch.load(self.checkpoint_path, map_location=self.device)

        # Extract config from checkpoint or use default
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
            # Default Phase 1 config
            config = BDHConfig(
                vocab_size=256,
                n_embd=1024,
                n_layer=16,
                n_head=16,
            )

        self.model = InstrumentedBDH(config)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model = self.model.to(self.device)
        self.model.eval()

        n_params = sum(p.numel() for p in self.model.parameters())
        print(f"  ✓ Loaded model: {n_params:,} parameters")

    def generate(self, prompt: str, max_length: int = 256, temperature: float = 0.7) -> str:
        """Generate text from prompt."""
        # Encode prompt
        input_ids = torch.tensor([ord(c) % 256 for c in prompt], dtype=torch.long)
        input_ids = input_ids.unsqueeze(0).to(self.device)

        # Limit input length
        if input_ids.shape[1] > 256:
            input_ids = input_ids[:, -256:]

        generated = input_ids

        with torch.no_grad():
            for _ in range(max_length):
                # Get predictions
                logits, _ = self.model(generated[:, -256:])

                # Sample next token
                next_token_logits = logits[:, -1, :] / temperature
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)

                # Append to sequence
                generated = torch.cat([generated, next_token], dim=1)

                # Stop at newline or end token
                if next_token.item() == ord('\n'):
                    break

        # Decode
        output_ids = generated[0].cpu().tolist()[len(input_ids[0]):]
        output = ''.join([chr(id % 256) for id in output_ids])

        return output

    def evaluate_benchmark(self, benchmark, max_samples: Optional[int] = None,
                          metrics_file: Optional[Path] = None) -> Dict:
        """Evaluate model on a benchmark with real-time metrics logging."""
        problems = benchmark.problems[:max_samples] if max_samples else benchmark.problems

        if not problems:
            return {'total': 0, 'correct': 0, 'accuracy': 0.0, 'results': []}

        print(f"\n📊 Evaluating {len(problems)} problems...")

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
        correct = 0

        for idx, problem in enumerate(problems):
            # Format problem
            prompt = benchmark.format_problem(problem)

            # Generate prediction
            start_time = time.time()
            prediction = self.generate(prompt, max_length=256)
            inference_time = time.time() - start_time

            # Check answer
            is_correct = benchmark.check_answer(problem, prediction)
            if is_correct:
                correct += 1

            # Store result
            result = {
                'id': problem['id'],
                'type': problem['type'],
                'prompt': prompt[:200] + '...' if len(prompt) > 200 else prompt,
                'prediction': prediction[:200] + '...' if len(prediction) > 200 else prediction,
                'correct': is_correct,
                'inference_time': inference_time,
                'timestamp': time.time(),
                'index': idx,
                'cumulative_accuracy': (correct / (idx + 1))
            }
            results.append(result)

            # Log to metrics file in real-time
            if metrics_file:
                with open(metrics_file, 'a') as f:
                    json.dump(result, f)
                    f.write('\n')

            # Progress
            if (idx + 1) % 10 == 0 or idx == 0:
                current_acc = correct / (idx + 1) * 100
                print(f"  Progress: {idx + 1}/{len(problems)} | "
                      f"Accuracy: {current_acc:.1f}% | "
                      f"Correct: {correct}", end='\r')

        accuracy = correct / len(problems) if problems else 0.0
        print(f"\n  ✓ Final Accuracy: {accuracy * 100:.2f}% ({correct}/{len(problems)})")

        return {
            'total': len(problems),
            'correct': correct,
            'accuracy': accuracy,
            'results': results
        }


# ============================================================================
# MAIN
# ============================================================================

def main():
    parser = argparse.ArgumentParser(description='Run baseline benchmark evaluation')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint (.pt file)')
    parser.add_argument('--benchmark', type=str, default='all',
                        choices=['arc', 'gsm8k', 'math', 'all'],
                        help='Which benchmark to run')
    parser.add_argument('--max-samples', type=int, default=None,
                        help='Maximum number of samples to evaluate (default: all)')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Device to use (cuda:0, cuda:1, cpu)')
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
        output_dir = benchmarks_dir / "results" / f"baseline_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*80}")
    print("BASELINE BENCHMARK EVALUATION")
    print(f"{'='*80}")
    print(f"Checkpoint: {checkpoint_path.name}")
    print(f"Benchmark: {args.benchmark}")
    print(f"Device: {args.device}")
    print(f"Output: {output_dir}")
    print(f"{'='*80}\n")

    # Load model
    evaluator = BenchmarkEvaluator(checkpoint_path, device=args.device)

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
        'benchmarks': {}
    }

    # Create metrics file for real-time dashboard
    metrics_file = output_dir / "metrics.jsonl"

    for name, benchmark in benchmarks.items():
        print(f"\n{'='*80}")
        print(f"Running {name.upper()} Benchmark")
        print(f"{'='*80}")

        results = evaluator.evaluate_benchmark(benchmark, args.max_samples, metrics_file)
        all_results[name] = results

        summary['benchmarks'][name] = {
            'total': results['total'],
            'correct': results['correct'],
            'accuracy': results['accuracy']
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
    for name, metrics in summary['benchmarks'].items():
        print(f"{name.upper():10s} | Accuracy: {metrics['accuracy']*100:6.2f}% | "
              f"Correct: {metrics['correct']:4d} / {metrics['total']:4d}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
