"""
Multi-Domain Reasoning Engine Training

Train BDH model on 8 diverse benchmarks with layer monitoring:
1. GSM8K - Grade School Math
2. MATH - Competition Math
3. ARC - Abstract Reasoning
4. MBPP - Python Programming
5. ETHICS - Moral Reasoning
6. Logic Reasoning - Logical Reasoning
7. LSAT - Law School Reasoning
8. FOLIO - First-Order Logic

Monitor:
- Layer activation patterns throughout training
- Domain-specific layer specialization
- Convergence dynamics
"""

import sys
import os
sys.path.append('code')

import torch
import torch.nn as nn
from pathlib import Path
import json
from datetime import datetime
from multi_domain_dataloader import create_multi_domain_loader

# Import BDH model
from BDH_model import BDHConfig, InstrumentedBDH

# Training configuration
BATCH_SIZE = 32
BLOCK_SIZE = 256
LEARNING_RATE = 1e-3
MAX_ITERS = 5000  # Train to convergence based on MATH findings
EVAL_INTERVAL = 100
EVAL_ITERS = 20
LOG_INTERVAL = 10
SAVE_INTERVAL = 500

# Device
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Using device: {device}")

# Output directory
OUTPUT_DIR = Path("experiments/reasoning_engine/runs") / f"multi_domain_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"\n{'='*80}")
print("MULTI-DOMAIN REASONING ENGINE TRAINING")
print(f"{'='*80}")
print(f"Output: {OUTPUT_DIR}")
print(f"Max iterations: {MAX_ITERS}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Block size: {BLOCK_SIZE}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"{'='*80}\n")


def save_config(config, path):
    """Save training configuration"""
    config_dict = {
        'batch_size': BATCH_SIZE,
        'block_size': BLOCK_SIZE,
        'learning_rate': LEARNING_RATE,
        'max_iters': MAX_ITERS,
        'model': {
            'n_embd': config.n_embd,
            'n_layer': config.n_layer,
            'n_head': config.n_head,
            'vocab_size': config.vocab_size,
        },
        'benchmarks': [
            'gsm8k', 'MATH', 'arc', 'mbpp', 'ethics',
            'logic_reasoning', 'lsat', 'folio'
        ]
    }

    with open(path, 'w') as f:
        json.dump(config_dict, f, indent=2)


def analyze_layer_activations(model, data_loader_fn, num_batches=10):
    """
    Analyze layer activation patterns

    Returns:
        Dict with layer statistics
    """
    model.eval()
    model.enable_capture()

    layer_stats = {i: [] for i in range(model.config.n_layer)}

    with torch.no_grad():
        for _ in range(num_batches):
            # Reset internals for this batch
            model.internals = {
                'x_sparse': [],
                'xy_sparse': [],
                'embeddings': [],
                'layer_outputs': [],
                'synapse_usage': [],
            }

            # Get batch and forward pass
            x, y = data_loader_fn()
            x, y = x.to(device), y.to(device)
            logits, loss = model(x, y)

            # Collect layer outputs
            for layer_idx, layer_output in enumerate(model.internals['layer_outputs']):
                # layer_output shape: (batch, seq_len, n_embd)
                abs_activations = layer_output.abs()

                # Compute statistics
                mean_activation = abs_activations.mean().item()
                max_activation = abs_activations.max().item()
                sparsity = (abs_activations < 0.01).float().mean().item()

                layer_stats[layer_idx].append({
                    'mean': mean_activation,
                    'max': max_activation,
                    'sparsity': sparsity,
                })

    model.disable_capture()
    model.train()

    # Average across batches
    summary = {}
    for layer_idx, stats_list in layer_stats.items():
        summary[f'layer_{layer_idx}'] = {
            'mean_activation': sum(s['mean'] for s in stats_list) / len(stats_list),
            'max_activation': max(s['max'] for s in stats_list),
            'sparsity': sum(s['sparsity'] for s in stats_list) / len(stats_list),
        }

    return summary


@torch.no_grad()
def estimate_loss(model, train_loader_fn, test_loader_fn, eval_iters):
    """Estimate loss on train and test sets"""
    out = {}
    model.eval()

    for split, loader_fn in [('train', train_loader_fn), ('test', test_loader_fn)]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            x, y = loader_fn()
            x, y = x.to(device), y.to(device)
            logits, loss = model(x, y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()

    model.train()
    return out


def train():
    """Main training loop"""

    # Create data loaders
    print("Loading datasets...")
    train_dataset, tokenizer, train_loader_fn = create_multi_domain_loader(
        split='train',
        batch_size=BATCH_SIZE,
        block_size=BLOCK_SIZE,
        seed=42
    )

    test_dataset, _, test_loader_fn = create_multi_domain_loader(
        split='test',
        batch_size=BATCH_SIZE,
        block_size=BLOCK_SIZE,
        seed=43
    )

    # Create model
    print("\nInitializing BDH model...")
    config = BDHConfig(
        vocab_size=256,  # Byte-level
        n_embd=256,
        n_layer=6,
        n_head=4,
        block_size=BLOCK_SIZE,
    )

    model = InstrumentedBDH(config)
    model = model.to(device)
    model.enable_capture()

    # Save config
    save_config(config, OUTPUT_DIR / "config.json")

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # Create optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # Training history
    history = {
        'train_loss': [],
        'test_loss': [],
        'layer_activations': [],
        'iterations': []
    }

    # Training loop
    print(f"\n{'='*80}")
    print("TRAINING START")
    print(f"{'='*80}\n")

    for iter_num in range(MAX_ITERS):

        # Evaluate and log
        if iter_num % EVAL_INTERVAL == 0 or iter_num == MAX_ITERS - 1:
            losses = estimate_loss(model, train_loader_fn, test_loader_fn, EVAL_ITERS)

            # Analyze layer activations
            layer_stats = analyze_layer_activations(model, train_loader_fn, num_batches=10)

            # Find dominant layer
            max_layer = max(
                range(config.n_layer),
                key=lambda i: layer_stats[f'layer_{i}']['max_activation']
            )
            max_activation = layer_stats[f'layer_{max_layer}']['max_activation']

            print(f"Iter {iter_num:4d} | "
                  f"Train: {losses['train']:.4f} | "
                  f"Test: {losses['test']:.4f} | "
                  f"Dominant: L{max_layer} ({max_activation:.2f})")

            # Save history
            history['train_loss'].append(losses['train'])
            history['test_loss'].append(losses['test'])
            history['layer_activations'].append(layer_stats)
            history['iterations'].append(iter_num)

            # Save history periodically
            with open(OUTPUT_DIR / "history.json", 'w') as f:
                json.dump(history, f, indent=2)

        # Save checkpoint
        if iter_num % SAVE_INTERVAL == 0 or iter_num == MAX_ITERS - 1:
            checkpoint_path = OUTPUT_DIR / f"checkpoint_iter_{iter_num}.pt"
            torch.save({
                'iteration': iter_num,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': history['train_loss'][-1] if history['train_loss'] else None,
                'test_loss': history['test_loss'][-1] if history['test_loss'] else None,
            }, checkpoint_path)
            print(f"  💾 Saved checkpoint: {checkpoint_path.name}")

        # Training step
        x, y = train_loader_fn()
        x, y = x.to(device), y.to(device)

        # Forward pass
        logits, loss = model(x, y)

        # Backward pass
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # Log training loss
        if iter_num % LOG_INTERVAL == 0:
            print(f"  Iter {iter_num:4d} | Loss: {loss.item():.4f}", end='\r')

    print(f"\n\n{'='*80}")
    print("TRAINING COMPLETE")
    print(f"{'='*80}")
    print(f"Final train loss: {history['train_loss'][-1]:.4f}")
    print(f"Final test loss: {history['test_loss'][-1]:.4f}")
    print(f"Output directory: {OUTPUT_DIR}")

    # Final layer analysis
    print(f"\nFinal Layer Activation Analysis:")
    final_stats = history['layer_activations'][-1]
    for layer_idx in range(config.n_layer):
        stats = final_stats[f'layer_{layer_idx}']
        print(f"  Layer {layer_idx}: "
              f"mean={stats['mean_activation']:.4f}, "
              f"max={stats['max_activation']:.2f}, "
              f"sparsity={stats['sparsity']:.2%}")

    # Create analysis report
    create_analysis_report(history, OUTPUT_DIR)


def create_analysis_report(history, output_dir):
    """Create markdown analysis report"""
    report_path = output_dir / "TRAINING_REPORT.md"

    with open(report_path, 'w') as f:
        f.write("# Multi-Domain Reasoning Engine - Training Report\n\n")
        f.write(f"**Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")

        f.write("## Configuration\n\n")
        f.write(f"- Batch size: {BATCH_SIZE}\n")
        f.write(f"- Block size: {BLOCK_SIZE}\n")
        f.write(f"- Learning rate: {LEARNING_RATE}\n")
        f.write(f"- Iterations: {MAX_ITERS}\n\n")

        f.write("## Benchmarks\n\n")
        benchmarks = [
            'GSM8K (Grade School Math)',
            'MATH (Competition Math)',
            'ARC (Abstract Reasoning)',
            'MBPP (Python Programming)',
            'ETHICS (Moral Reasoning)',
            'Logic Reasoning (Logical Reasoning)',
            'LSAT (Law School Reasoning)',
            'FOLIO (First-Order Logic)'
        ]
        for b in benchmarks:
            f.write(f"- {b}\n")

        f.write("\n## Training Results\n\n")
        f.write(f"- Initial train loss: {history['train_loss'][0]:.4f}\n")
        f.write(f"- Final train loss: {history['train_loss'][-1]:.4f}\n")
        f.write(f"- Initial test loss: {history['test_loss'][0]:.4f}\n")
        f.write(f"- Final test loss: {history['test_loss'][-1]:.4f}\n\n")

        f.write("## Layer Activation Progression\n\n")
        f.write("| Iteration | Dominant Layer | Max Activation |\n")
        f.write("|-----------|----------------|----------------|\n")

        for i, iter_num in enumerate(history['iterations']):
            stats = history['layer_activations'][i]
            max_layer = max(
                range(6),
                key=lambda l: stats[f'layer_{l}']['max_activation']
            )
            max_act = stats[f'layer_{max_layer}']['max_activation']
            f.write(f"| {iter_num} | Layer {max_layer} | {max_act:.2f} |\n")

        f.write("\n## Final Layer Statistics\n\n")
        final_stats = history['layer_activations'][-1]
        f.write("| Layer | Mean Activation | Max Activation | Sparsity |\n")
        f.write("|-------|-----------------|----------------|----------|\n")

        for layer_idx in range(6):
            stats = final_stats[f'layer_{layer_idx}']
            f.write(f"| {layer_idx} | "
                   f"{stats['mean_activation']:.4f} | "
                   f"{stats['max_activation']:.2f} | "
                   f"{stats['sparsity']:.2%} |\n")

    print(f"\n📄 Analysis report saved: {report_path}")


if __name__ == "__main__":
    train()
