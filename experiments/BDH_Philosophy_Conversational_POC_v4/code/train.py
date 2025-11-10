#!/usr/bin/env python3
"""
BDH Philosophy Conversational POC v4 - Pure Hebbian Learning (No Backprop)

Hypothesis: Can Hebbian learning ALONE stabilize a pre-trained model, or does it
need gradient descent? This isolates the Hebbian mechanism from backprop optimization.

**v4 Strategy**:
- Resume from v1's final checkpoint (same starting point as v3)
- DISABLE backpropagation entirely (no optimizer.step())
- ONLY allow Hebbian learning during forward passes
- Run another 58K iterations (second epoch)
- Goal: Test if pure Hebbian adaptation can stabilize performance

Dataset: 15M characters (25% classical, 50% Stack Exchange, 25% Reddit)
Architecture: 12 iterations × 1024D × 8 heads (~403M params)
Training: Pure Hebbian learning only, ~5 hours
"""

import sys
import json
import time
import math
import argparse
from pathlib import Path
from datetime import datetime

import torch
import torch.nn.functional as F
import numpy as np

# Add BDH root to path
BDH_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(BDH_ROOT))

from bdh import BDH, BDHConfig
from src.utils import add_clean_start_argument, handle_clean_start, generate_experiment_readme

# ============================================================================
# Configuration
# ============================================================================

CONFIG = {
    "experiment": "BDH_Philosophy_Conversational_POC_v4",
    "version": "4.0",
    "hypothesis": "Pure Hebbian learning (no backprop) can adapt and potentially stabilize a pre-trained model through activity-dependent synaptic strengthening alone",

    # Model architecture
    "model": {
        "n_embd": 1024,
        "n_layer": 12,
        "n_head": 8,
        "vocab_size": 256,
        "layer0_topk": None
    },

    # Training configuration
    "batch_size": 1,
    "block_size": 256,
    "max_iters": 58593,         # Another full pass
    "device": "cuda:1",         # GPU1 (v3 uses GPU0)

    # Resume from v1
    "resume_checkpoint": "../../BDH_Philosophy_Conversational_POC/runs/20251109_010908/checkpoints/checkpoint_final.pt",

    # NO BACKPROP - Pure Hebbian only
    "hebbian_only": True,  # Flag to document this is pure Hebbian

    # Logging
    "log_interval": 100,
    "checkpoint_interval": 5000,
    "keep_checkpoints": 3,

    # Dataset
    "dataset_path": "../data/interleaved_15M.txt"
}

# ============================================================================
# Dataset Preparation
# ============================================================================

def load_dataset(path: str) -> torch.Tensor:
    """Load text dataset and convert to byte-level tokens."""
    print(f"\nLoading dataset: {path}")

    dataset_path = Path(path)
    if not dataset_path.exists():
        print(f"❌ Dataset not found: {path}")
        sys.exit(1)

    text = dataset_path.read_text(encoding='utf-8')
    print(f"✓ Loaded {len(text):,} characters")

    # Convert to byte-level tokens (0-255)
    data = torch.tensor([ord(c) % 256 for c in text], dtype=torch.long)
    print(f"✓ Encoded to {len(data):,} tokens")

    return data

def get_batch(data: torch.Tensor, block_size: int, device: str):
    """Get random training batch."""
    ix = torch.randint(len(data) - block_size, (1,))
    x = data[ix:ix+block_size].unsqueeze(0).to(device)
    y = data[ix+1:ix+block_size+1].unsqueeze(0).to(device)
    return x, y

# ============================================================================
# Metrics Tracking
# ============================================================================

def compute_hebbian_metrics(model: BDH) -> dict:
    """Compute Hebbian state metrics."""
    metrics = {}

    with torch.no_grad():
        encoder_norm = torch.norm(model.encoder).item()
        decoder_norm = torch.norm(model.decoder).item()

        metrics["encoder_norm"] = encoder_norm
        metrics["decoder_norm"] = decoder_norm

    return metrics

def compute_training_metrics(logits: torch.Tensor, targets: torch.Tensor, loss: float) -> dict:
    """Compute standard training metrics."""
    with torch.no_grad():
        preds = logits.argmax(dim=-1)
        accuracy = (preds == targets).float().mean().item()
        perplexity = torch.exp(torch.tensor(loss)).item()

    return {
        "train_loss": loss,
        "train_accuracy": accuracy * 100,
        "perplexity": perplexity
    }

# ============================================================================
# Training Loop
# ============================================================================

def train():
    """Main training loop - HEBBIAN ONLY (no backprop)."""

    # Parse arguments
    parser = add_clean_start_argument(argparse.ArgumentParser())
    args = parser.parse_args()

    # Setup output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(__file__).parent.parent / "runs" / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    # Handle clean-start
    handle_clean_start(output_dir, args.clean_start)

    print("=" * 70)
    print("BDH Philosophy Conversational POC v4 - PURE HEBBIAN LEARNING")
    print("=" * 70)
    print(f"\nOutput: {output_dir}")
    print(f"Device: {CONFIG['device']}")
    print(f"Model: {CONFIG['model']['n_layer']} iterations × {CONFIG['model']['n_embd']}D × {CONFIG['model']['n_head']} heads")
    print(f"Training: Second pass - {CONFIG['max_iters']:,} iterations")
    print(f"⚠️  HEBBIAN LEARNING ONLY - NO BACKPROPAGATION")
    print(f"Resuming from: v1 final checkpoint")
    print()

    # Save configuration
    config_file = output_dir / "config.json"
    with open(config_file, 'w') as f:
        json.dump(CONFIG, f, indent=2)
    print(f"✓ Saved config: {config_file}")

    # Generate README
    generate_experiment_readme(
        output_dir=output_dir,
        config=CONFIG,
        experiment_name="BDH Philosophy Conversational POC v4 (Pure Hebbian)",
        hypothesis="Pure Hebbian learning (activity-dependent synaptic strengthening) can adapt model without gradient descent. Tests whether Hebbian mechanism alone can stabilize or if backprop is required.",
        architecture_notes="403M parameter model. Resuming from v1's final checkpoint. NO BACKPROP - only Hebbian learning during forward passes. Parameters updated ONLY through xy_sparse = x_sparse * y_sparse strengthening."
    )

    # Load dataset
    data = load_dataset(CONFIG['dataset_path'])

    # Initialize model
    print("\nInitializing model...")
    model_config = BDHConfig(
        n_layer=CONFIG['model']['n_layer'],
        n_embd=CONFIG['model']['n_embd'],
        n_head=CONFIG['model']['n_head'],
        vocab_size=CONFIG['model']['vocab_size'],
        dropout=0.1
    )
    model = BDH(model_config)

    # Load checkpoint from v1
    checkpoint_path = Path(__file__).parent.parent / CONFIG['resume_checkpoint']
    if checkpoint_path.exists():
        print(f"\n🔄 Resuming from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✓ Loaded v1 model at iteration {checkpoint.get('iteration', 'unknown')}")
        print(f"   Previous loss: {checkpoint.get('loss', 'unknown'):.4f}")
    else:
        print(f"\n⚠️  Checkpoint not found: {checkpoint_path}")
        print("   Starting from scratch (will wait for v1 to complete)")
        return

    model = model.to(CONFIG['device'])
    model.eval()  # Set to eval mode - no dropout, just Hebbian
    n_params = sum(p.numel() for p in model.parameters())
    print(f"✓ Model: {n_params:,} parameters")

    # NO OPTIMIZER - Pure Hebbian only
    print(f"\n⚠️  NO OPTIMIZER CREATED - Pure Hebbian learning mode")

    # Metrics file
    metrics_file = output_dir / "metrics.jsonl"

    # Checkpoints directory
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    print(f"\n{'='*70}")
    print("Starting Pure Hebbian Training (No Backprop)")
    print(f"{'='*70}\n")

    start_time = time.time()

    for iteration in range(CONFIG['max_iters']):
        iter_start = time.time()

        # Get batch
        x, y = get_batch(data, CONFIG['block_size'], CONFIG['device'])

        # Forward pass ONLY - Hebbian learning happens automatically in BDH
        # This updates the attention state through xy_sparse = x_sparse * y_sparse
        with torch.no_grad():  # Ensure no gradients are computed
            logits, loss = model(x, targets=y)

        # NO BACKWARD PASS
        # NO optimizer.step()
        # Parameters change ONLY through Hebbian strengthening during forward

        iter_time = time.time() - iter_start

        # Log metrics
        if iteration % CONFIG['log_interval'] == 0 or iteration == CONFIG['max_iters'] - 1:
            elapsed = time.time() - start_time
            remaining = (CONFIG['max_iters'] - iteration) * (elapsed / (iteration + 1))

            # Compute all metrics
            training_metrics = compute_training_metrics(logits, y, loss.item())
            hebbian_metrics = compute_hebbian_metrics(model)

            # Combine metrics
            metrics = {
                "iteration": iteration,
                "timestamp": time.time(),
                "elapsed_sec": elapsed,
                "iter_time_ms": iter_time * 1000,
                "hebbian_only": True,  # Mark this is pure Hebbian
                **training_metrics,
                **hebbian_metrics
            }

            # Write to JSONL
            with open(metrics_file, 'a') as f:
                json.dump(metrics, f)
                f.write('\n')

            # Console output
            print(f"Iter {iteration:6d}/{CONFIG['max_iters']:6d} | "
                  f"Loss: {training_metrics['train_loss']:.4f} | "
                  f"Acc: {training_metrics['train_accuracy']:5.2f}% | "
                  f"Ppl: {training_metrics['perplexity']:7.2f} | "
                  f"[HEBBIAN ONLY] | "
                  f"Time: {iter_time*1000:.1f}ms | "
                  f"ETA: {remaining/3600:.1f}h")

        # Checkpoint
        if iteration % CONFIG['checkpoint_interval'] == 0 and iteration > 0:
            checkpoint_path = checkpoint_dir / f"checkpoint_{iteration:06d}.pt"
            torch.save({
                'iteration': iteration,
                'model_state_dict': model.state_dict(),
                'config': CONFIG,
                'loss': loss.item(),
                'hebbian_only': True
            }, checkpoint_path)
            print(f"\n✓ Checkpoint saved: {checkpoint_path}")

            # Keep only last N checkpoints
            checkpoints = sorted(checkpoint_dir.glob("checkpoint_*.pt"))
            if len(checkpoints) > CONFIG['keep_checkpoints']:
                for old_ckpt in checkpoints[:-CONFIG['keep_checkpoints']]:
                    old_ckpt.unlink()
            print()

    # Final checkpoint
    final_checkpoint = checkpoint_dir / "checkpoint_final.pt"
    torch.save({
        'iteration': CONFIG['max_iters'],
        'model_state_dict': model.state_dict(),
        'config': CONFIG,
        'loss': loss.item(),
        'hebbian_only': True
    }, final_checkpoint)

    total_time = time.time() - start_time

    print(f"\n{'='*70}")
    print("Pure Hebbian Training Complete!")
    print(f"{'='*70}")
    print(f"Total iterations: {CONFIG['max_iters']:,}")
    print(f"Total time: {total_time/3600:.2f} hours")
    print(f"Final loss: {loss.item():.4f}")
    print(f"Metrics: {metrics_file}")
    print()

if __name__ == "__main__":
    train()
