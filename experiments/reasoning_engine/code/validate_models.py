#!/usr/bin/env python3
"""
Comprehensive Validation of Baseline vs Fine-Tuned Models

This script evaluates models on CLEAN validation benchmarks that were
NEVER used in training or fine-tuning. This tests true generalization,
not memorization.

Validation Benchmarks:
- HumanEval: Code generation (tests MBPP generalization)
- ProntoQA: Logic reasoning (tests logic/LSAT generalization)
- HellaSwag: Common sense reasoning (new domain)
- MMLU: General knowledge across 57 subjects (new domain)
- WinoGrande: Pronoun resolution (new domain)
"""

import os
import sys
import json
from pathlib import Path
from typing import Dict, List, Tuple
import torch
import torch.nn as nn
from collections import defaultdict

# Add parent directories to path
sys.path.insert(0, os.path.abspath('../../..'))
sys.path.insert(0, os.path.abspath('.'))

from bdh import BDHConfig
from src.models.bdh_instrumented import InstrumentedBDH

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Model configuration (must match training config)
BATCH_SIZE = 16
BLOCK_SIZE = 256

# Data paths
DATA_DIR = Path(__file__).parent.parent / "data" / "processed"
RUNS_DIR = Path(__file__).parent.parent / "runs"

# Validation benchmarks (CLEAN - never used in training/fine-tuning)
VALIDATION_BENCHMARKS = {
    'humaneval': 'Code generation (MBPP transfer)',
    'prontoqa': 'Logic reasoning (Logic/LSAT transfer)',
    'hellaswag': 'Common sense reasoning',
    'mmlu': 'General knowledge (57 subjects)',
    'winogrande': 'Pronoun resolution',
}


def load_model(checkpoint_path: str) -> InstrumentedBDH:
    """Load model from checkpoint"""
    print(f"Loading model from {checkpoint_path}...")

    # Hardcoded config (same for all BDH models in this experiment)
    config = BDHConfig(
        vocab_size=256,  # UTF-8 bytes
        n_embd=256,
        n_layer=6,
        n_head=4,
    )

    # Create model
    model = InstrumentedBDH(config)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    iteration = checkpoint.get('iteration', 'unknown')
    print(f"✓ Model loaded (iteration {iteration})")
    return model


def load_benchmark_text(benchmark_name: str) -> str:
    """Load benchmark text file"""
    filepath = DATA_DIR / benchmark_name / "test.txt"
    print(f"Loading {benchmark_name} from {filepath}...")

    with open(filepath, 'r') as f:
        text = f.read()

    # Count problems
    num_problems = text.count("=== Problem")
    print(f"✓ {benchmark_name}: {num_problems} problems, {len(text)} chars")

    return text


def get_batch_from_text(text: str, batch_size: int, block_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample random batch from text using UTF-8 encoding"""
    x_list, y_list = [], []

    # Encode entire text as UTF-8 bytes
    tokens = list(text.encode('utf-8', errors='ignore'))

    if len(tokens) < block_size + 1:
        # Text too short, pad it
        tokens.extend([0] * (block_size + 1 - len(tokens)))

    for _ in range(batch_size):
        # Random starting position
        max_start = len(tokens) - block_size - 1
        if max_start <= 0:
            start = 0
        else:
            start = torch.randint(0, max_start, (1,)).item()

        # Extract sequence
        x = tokens[start:start + block_size]
        y = tokens[start + 1:start + block_size + 1]

        x_list.append(x)
        y_list.append(y)

    # Convert to tensors
    x_tensor = torch.tensor(x_list, dtype=torch.long)
    y_tensor = torch.tensor(y_list, dtype=torch.long)

    return x_tensor, y_tensor


def calculate_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Calculate per-token accuracy"""
    predictions = logits.argmax(dim=-1)
    correct = (predictions == targets).float()
    return correct.mean().item()


def analyze_layer_activations(model: InstrumentedBDH, x: torch.Tensor, y: torch.Tensor) -> Tuple[Dict, torch.Tensor, torch.Tensor]:
    """
    Analyze layer activation patterns during forward pass
    Returns: (layer_stats, logits, loss)
    """
    model.enable_capture()
    model.internals = {
        'x_sparse': [],
        'xy_sparse': [],
        'embeddings': [],
        'layer_outputs': [],
        'synapse_usage': [],
    }

    logits, loss = model(x, y)

    layer_stats = {}
    for layer_idx, layer_output in enumerate(model.internals['layer_outputs']):
        abs_activations = layer_output.abs()
        layer_stats[f'layer_{layer_idx}'] = {
            'mean': abs_activations.mean().item(),
            'max': abs_activations.max().item(),
            'sparsity': (abs_activations < 0.01).float().mean().item(),
        }

    model.disable_capture()
    return layer_stats, logits, loss


def evaluate_benchmark(
    model: InstrumentedBDH,
    benchmark_text: str,
    benchmark_name: str,
    num_batches: int = 100
) -> Dict:
    """
    Evaluate model on a validation benchmark

    Returns:
        dict with keys: accuracy, layer_activations, dominant_layer
    """
    model.eval()

    total_loss = 0.0
    total_accuracy = 0.0
    layer_activations = []

    print(f"\nEvaluating {benchmark_name}...")
    print(f"  Sampling {num_batches} batches of size {BATCH_SIZE}")

    with torch.no_grad():
        for i in range(num_batches):
            # Get batch
            x, y = get_batch_from_text(benchmark_text, BATCH_SIZE, BLOCK_SIZE)
            x, y = x.to(device), y.to(device)

            # Get activations and predictions
            layer_stats, logits, loss = analyze_layer_activations(model, x, y)

            # Calculate accuracy
            accuracy = calculate_accuracy(logits, y)

            total_loss += loss.item()
            total_accuracy += accuracy
            layer_activations.append(layer_stats)

            # Progress indicator
            if (i + 1) % 20 == 0:
                print(f"  Batch {i+1}/{num_batches}: loss={loss.item():.4f}, accuracy={accuracy:.4f}")

    # Calculate averages
    avg_loss = total_loss / num_batches
    avg_accuracy = total_accuracy / num_batches

    # Average layer activations (find max 'max' value across all batches)
    avg_layer_stats = {}
    num_layers = len(layer_activations[0])  # Get number of layers from first batch
    for layer_idx in range(num_layers):
        layer_key = f'layer_{layer_idx}'
        avg_layer_stats[layer_key] = {
            'mean': sum(s[layer_key]['mean'] for s in layer_activations) / len(layer_activations),
            'max': max(s[layer_key]['max'] for s in layer_activations),
            'sparsity': sum(s[layer_key]['sparsity'] for s in layer_activations) / len(layer_activations),
        }

    # Find dominant layer (highest max activation)
    dominant_layer = max(range(num_layers), key=lambda i: avg_layer_stats[f'layer_{i}']['max'])

    results = {
        'accuracy': avg_accuracy,
        'loss': avg_loss,
        'layer_activations': avg_layer_stats,
        'dominant_layer': dominant_layer,
    }

    print(f"✓ {benchmark_name}: accuracy={avg_accuracy:.4f}, dominant_layer=L{dominant_layer}")

    return results


def run_validation_suite(
    baseline_checkpoint: str,
    finetuned_checkpoint: str,
    num_batches: int = 100,
    output_dir: str = None
) -> Dict:
    """
    Run comprehensive validation comparing baseline vs fine-tuned models

    Returns:
        dict with structure:
        {
            'baseline': {benchmark_name: results_dict},
            'finetuned': {benchmark_name: results_dict},
        }
    """
    print("=" * 70)
    print("COMPREHENSIVE VALIDATION SUITE")
    print("=" * 70)
    print(f"\nBaseline model: {baseline_checkpoint}")
    print(f"Fine-tuned model: {finetuned_checkpoint}")
    print(f"\nValidation benchmarks (CLEAN - never used in training):")
    for name, description in VALIDATION_BENCHMARKS.items():
        print(f"  - {name}: {description}")
    print()

    # Load models
    print("\n" + "=" * 70)
    print("LOADING MODELS")
    print("=" * 70)
    baseline_model = load_model(baseline_checkpoint)
    finetuned_model = load_model(finetuned_checkpoint)

    # Load benchmark texts
    print("\n" + "=" * 70)
    print("LOADING BENCHMARKS")
    print("=" * 70)
    benchmark_texts = {}
    for benchmark_name in VALIDATION_BENCHMARKS.keys():
        benchmark_texts[benchmark_name] = load_benchmark_text(benchmark_name)

    # Evaluate baseline model
    print("\n" + "=" * 70)
    print("EVALUATING BASELINE MODEL")
    print("=" * 70)
    baseline_results = {}
    for benchmark_name, benchmark_text in benchmark_texts.items():
        baseline_results[benchmark_name] = evaluate_benchmark(
            baseline_model, benchmark_text, benchmark_name, num_batches
        )

    # Evaluate fine-tuned model
    print("\n" + "=" * 70)
    print("EVALUATING FINE-TUNED MODEL")
    print("=" * 70)
    finetuned_results = {}
    for benchmark_name, benchmark_text in benchmark_texts.items():
        finetuned_results[benchmark_name] = evaluate_benchmark(
            finetuned_model, benchmark_text, benchmark_name, num_batches
        )

    # Compile results
    results = {
        'baseline': baseline_results,
        'finetuned': finetuned_results,
        'metadata': {
            'baseline_checkpoint': baseline_checkpoint,
            'finetuned_checkpoint': finetuned_checkpoint,
            'num_batches_per_benchmark': num_batches,
            'batch_size': BATCH_SIZE,
            'benchmarks': VALIDATION_BENCHMARKS,
        }
    }

    # Print summary
    print("\n" + "=" * 70)
    print("VALIDATION RESULTS SUMMARY")
    print("=" * 70)
    print(f"\n{'Benchmark':<15} {'Baseline':<12} {'Fine-Tuned':<12} {'Δ Accuracy':<12} {'Layer (B→F)'}")
    print("-" * 70)

    for benchmark_name in VALIDATION_BENCHMARKS.keys():
        baseline_acc = baseline_results[benchmark_name]['accuracy']
        finetuned_acc = finetuned_results[benchmark_name]['accuracy']
        delta = finetuned_acc - baseline_acc
        baseline_layer = baseline_results[benchmark_name]['dominant_layer']
        finetuned_layer = finetuned_results[benchmark_name]['dominant_layer']

        delta_str = f"{delta:+.4f}" if delta != 0 else "0.0000"
        print(f"{benchmark_name:<15} {baseline_acc:.4f}       {finetuned_acc:.4f}       {delta_str}       L{baseline_layer} → L{finetuned_layer}")

    # Calculate average improvement
    total_delta = sum(
        finetuned_results[name]['accuracy'] - baseline_results[name]['accuracy']
        for name in VALIDATION_BENCHMARKS.keys()
    )
    avg_delta = total_delta / len(VALIDATION_BENCHMARKS)
    avg_pct_improvement = (avg_delta / sum(baseline_results[name]['accuracy'] for name in VALIDATION_BENCHMARKS.keys())) * len(VALIDATION_BENCHMARKS) * 100

    print("-" * 70)
    print(f"{'AVERAGE':<15} {'':<12} {'':<12} {avg_delta:+.4f}       ({avg_pct_improvement:+.2f}%)")
    print("=" * 70)

    # Save results
    if output_dir:
        output_path = Path(output_dir) / "validation_results.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"\n✓ Results saved to {output_path}")

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="Validate baseline vs fine-tuned models")
    parser.add_argument(
        '--baseline',
        type=str,
        default='../runs/finetune_20251101_111453/checkpoint_iter_4999.pt',
        help='Path to baseline checkpoint'
    )
    parser.add_argument(
        '--finetuned',
        type=str,
        default='../runs/finetune_20251101_111453/checkpoint_after_gutenberg.pt',
        help='Path to fine-tuned checkpoint'
    )
    parser.add_argument(
        '--num-batches',
        type=int,
        default=100,
        help='Number of batches to evaluate per benchmark'
    )
    parser.add_argument(
        '--output-dir',
        type=str,
        default='../runs/finetune_20251101_111453/validation',
        help='Output directory for results'
    )

    args = parser.parse_args()

    # Run validation
    results = run_validation_suite(
        baseline_checkpoint=args.baseline,
        finetuned_checkpoint=args.finetuned,
        num_batches=args.num_batches,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()
