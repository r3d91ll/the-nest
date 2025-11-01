"""
Train BDH on Balanced Multi-Domain Dataset

8 domains with strong reasoning emphasis:
- MATH, GSM8K, ARC, Logic, LSAT, FOLIO, MBPP, Gutenberg
"""

import sys
import os

# Add parent directories to path for imports
sys.path.insert(0, os.path.abspath('../../..'))
sys.path.insert(0, os.path.abspath('.'))

import torch
import torch.nn as nn
from pathlib import Path
import json
from datetime import datetime
from balanced_dataloader import create_balanced_loader

# Import BDH model
from bdh import BDHConfig
from src.models.bdh_instrumented import InstrumentedBDH

# Training configuration
BATCH_SIZE = 16
BLOCK_SIZE = 256
LEARNING_RATE = 1e-3
MAX_ITERS = 5000
EVAL_INTERVAL = 1000  # Reduced from 100 - only 5 evals total (less memory pressure!)
EVAL_ITERS = 20
LOG_INTERVAL = 10
SAVE_INTERVAL = 500

# Explicitly use GPU 0 (RTX A6000 with 46GB)
if torch.cuda.is_available():
    device = 'cuda:0'
    torch.cuda.set_device(0)
else:
    device = 'cpu'
print(f"Using device: {device}")
if device.startswith('cuda'):
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

OUTPUT_DIR = Path("../runs") / f"balanced_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print(f"\n{'='*80}")
print("BALANCED MULTI-DOMAIN TRAINING")
print(f"{'='*80}")
print(f"Output: {OUTPUT_DIR}")
print(f"Device: {device}")
print(f"Max iterations: {MAX_ITERS}")
print(f"Batch size: {BATCH_SIZE}")
print(f"Block size: {BLOCK_SIZE}")
print(f"Learning rate: {LEARNING_RATE}")
print(f"{'='*80}\n")


def analyze_layer_activations(model, data_loader_fn, num_batches=10):
    """Analyze layer activation patterns"""
    model.eval()
    model.enable_capture()

    layer_stats = {i: [] for i in range(model.config.n_layer)}

    with torch.no_grad():
        for _ in range(num_batches):
            model.internals = {
                'x_sparse': [],
                'xy_sparse': [],
                'embeddings': [],
                'layer_outputs': [],
                'synapse_usage': [],
            }

            x, y = data_loader_fn()
            x, y = x.to(device), y.to(device)
            logits, loss = model(x, y)

            for layer_idx, layer_output in enumerate(model.internals['layer_outputs']):
                abs_activations = layer_output.abs()
                layer_stats[layer_idx].append({
                    'mean': abs_activations.mean().item(),
                    'max': abs_activations.max().item(),
                    'sparsity': (abs_activations < 0.01).float().mean().item(),
                })

    model.disable_capture()
    model.train()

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

    print("Loading train dataset ONLY (no test during training)...")
    train_dataset, tokenizer, train_loader_fn = create_balanced_loader(
        split='train',
        batch_size=BATCH_SIZE,
        block_size=BLOCK_SIZE,
        seed=42
    )
    print("Train loaded (152GB). Test evaluation will be done separately after training.")

    print("\nInitializing BDH model...")
    config = BDHConfig(
        vocab_size=256,
        n_embd=256,
        n_layer=6,
        n_head=4,
    )

    model = InstrumentedBDH(config)
    model = model.to(device)
    model.enable_capture()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # Save config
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
        'domains': ['MATH', 'gsm8k_balanced', 'arc', 'logic_reasoning',
                    'lsat', 'folio', 'mbpp', 'gutenberg']
    }
    with open(OUTPUT_DIR / "config.json", 'w') as f:
        json.dump(config_dict, f, indent=2)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    history = {
        'train_loss': [],
        'layer_activations': [],
        'iterations': []
    }

    print(f"\n{'='*80}")
    print("TRAINING START")
    print(f"{'='*80}\n")

    for iter_num in range(MAX_ITERS):

        # Evaluate TRAIN ONLY (no test during training to avoid OOM!)
        if iter_num % EVAL_INTERVAL == 0 or iter_num == MAX_ITERS - 1:
            # Only evaluate on training data
            train_loss = 0.0
            model.eval()
            with torch.no_grad():
                for k in range(EVAL_ITERS):
                    x, y = train_loader_fn()
                    x, y = x.to(device), y.to(device)
                    logits, loss = model(x, y)
                    train_loss += loss.item()
            train_loss /= EVAL_ITERS
            model.train()

            layer_stats = analyze_layer_activations(model, train_loader_fn, num_batches=10)

            max_layer = max(
                range(config.n_layer),
                key=lambda i: layer_stats[f'layer_{i}']['max_activation']
            )
            max_activation = layer_stats[f'layer_{max_layer}']['max_activation']

            print(f"Iter {iter_num:4d} | "
                  f"Train: {train_loss:.4f} | "
                  f"Dominant: L{max_layer} ({max_activation:.2f})")

            history['train_loss'].append(train_loss)
            history['layer_activations'].append(layer_stats)
            history['iterations'].append(iter_num)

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
            }, checkpoint_path)
            print(f"  💾 Saved: {checkpoint_path.name}")

        # Training step
        x, y = train_loader_fn()
        x, y = x.to(device), y.to(device)

        logits, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if iter_num % LOG_INTERVAL == 0:
            print(f"  Iter {iter_num:4d} | Loss: {loss.item():.4f}", end='\r')

    print(f"\n\n{'='*80}")
    print("TRAINING COMPLETE")
    print(f"{'='*80}")
    print(f"Final train loss: {history['train_loss'][-1]:.4f}")
    print(f"Output: {OUTPUT_DIR}")
    print("\nNote: Test evaluation should be done separately after training.")

    print(f"\nFinal Layer Analysis:")
    final_stats = history['layer_activations'][-1]
    for layer_idx in range(config.n_layer):
        stats = final_stats[f'layer_{layer_idx}']
        print(f"  L{layer_idx}: mean={stats['mean_activation']:.4f}, "
              f"max={stats['max_activation']:.2f}, "
              f"sparsity={stats['sparsity']:.2%}")


if __name__ == "__main__":
    train()
