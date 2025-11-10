#!/usr/bin/env python3
"""
BDH Philosophy Conversational POC v2 - Training Script with LR Decay

Hypothesis: Natural conversational philosophy data will drive iteration-depth
specialization through Hebbian self-organization, WITHOUT pedagogical staging.

**v2 Changes**: Added cosine learning rate decay starting at iteration 30,000
to prevent late-training instability observed in v1.

Dataset: 15M characters (25% classical, 50% Stack Exchange, 25% Reddit)
Architecture: 12 iterations × 1024D × 8 heads (~403M params)
Training: block_size=256, ~58K iterations (~5 hours)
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
    "experiment": "BDH_Philosophy_Conversational_POC_v2",
    "version": "2.0",
    "hypothesis": "Natural conversational philosophy data drives iteration-depth specialization through Hebbian self-organization",

    # Model architecture
    "model": {
        "n_embd": 1024,
        "n_layer": 12,      # 12 iterations through shared encoder
        "n_head": 8,
        "vocab_size": 256,  # Byte-level (character) encoding
        "layer0_topk": None # NO constraint - test natural emergence
    },

    # Training configuration
    "batch_size": 1,
    "block_size": 256,      # Optimized for speed (~5 hours)
    "learning_rate": 1e-4,
    "lr_decay_start": 30000,  # NEW: Start decay at 30K iterations
    "lr_decay_end": 58593,    # NEW: Decay to min_lr by end
    "min_lr": 1e-5,           # NEW: Minimum learning rate (10x lower)
    "max_iters": 58593,       # 15M chars / 256 = 58,593 iterations
    "device": "cuda:1",       # GPU1 (v1 is on GPU0)

    # Logging
    "log_interval": 100,    # Log metrics every 100 iterations
    "checkpoint_interval": 5000,
    "keep_checkpoints": 3,

    # Dataset
    "dataset_path": "../data/interleaved_15M.txt"
}

# Target iteration depths for tracking specialization
TRACK_ITERATIONS = [0, 3, 6, 9, 11]  # Early, mid, deep, final

# ============================================================================
# Learning Rate Schedule
# ============================================================================

def get_lr(iteration: int) -> float:
    """
    Get learning rate for current iteration with cosine decay.

    - Iterations 0 to lr_decay_start: constant at learning_rate
    - Iterations lr_decay_start to lr_decay_end: cosine decay to min_lr
    """
    if iteration < CONFIG['lr_decay_start']:
        return CONFIG['learning_rate']

    if iteration >= CONFIG['lr_decay_end']:
        return CONFIG['min_lr']

    # Cosine decay
    decay_ratio = (iteration - CONFIG['lr_decay_start']) / (CONFIG['lr_decay_end'] - CONFIG['lr_decay_start'])
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))  # 1.0 -> 0.0

    return CONFIG['min_lr'] + (CONFIG['learning_rate'] - CONFIG['min_lr']) * coeff

# ============================================================================
# Dataset Preparation
# ============================================================================

def load_dataset(path: str) -> torch.Tensor:
    """Load text dataset and convert to byte-level tokens."""
    print(f"\nLoading dataset: {path}")

    dataset_path = Path(path)
    if not dataset_path.exists():
        print(f"❌ Dataset not found: {path}")
        print(f"   Please run: python build_dataset.py")
        sys.exit(1)

    text = dataset_path.read_text(encoding='utf-8')
    print(f"✓ Loaded {len(text):,} characters")

    # Convert to byte-level tokens (0-255)
    data = torch.tensor([ord(c) % 256 for c in text], dtype=torch.long)
    print(f"✓ Encoded to {len(data):,} tokens")

    return data

def get_batch(data: torch.Tensor, block_size: int, device: str):
    """Get random training batch."""
    ix = torch.randint(len(data) - block_size, (1,))  # batch_size=1
    x = data[ix:ix+block_size].unsqueeze(0).to(device)
    y = data[ix+1:ix+block_size+1].unsqueeze(0).to(device)
    return x, y

# ============================================================================
# Metrics Tracking
# ============================================================================

def compute_iteration_metrics(model: BDH, x: torch.Tensor) -> dict:
    """
    Compute per-iteration activation metrics.

    NOTE: Full per-iteration tracking requires model instrumentation.
    For POC, we'll track overall model statistics.
    TODO: Use InstrumentedBDH for detailed iteration-depth analysis.
    """
    metrics = {}

    # For now, just return placeholder metrics
    # Full implementation requires InstrumentedBDH from src/models/
    return metrics

def compute_hebbian_metrics(model: BDH) -> dict:
    """
    Compute Hebbian state metrics.

    NOTE: Simplified for POC. Full analysis requires model instrumentation.
    """
    metrics = {}

    with torch.no_grad():
        # Track encoder/decoder norms as proxy for synaptic strength
        encoder_norm = torch.norm(model.encoder).item()
        decoder_norm = torch.norm(model.decoder).item()

        metrics["encoder_norm"] = encoder_norm
        metrics["decoder_norm"] = decoder_norm

    return metrics

def compute_training_metrics(logits: torch.Tensor, targets: torch.Tensor, loss: float) -> dict:
    """Compute standard training metrics."""
    with torch.no_grad():
        # Accuracy
        preds = logits.argmax(dim=-1)
        accuracy = (preds == targets).float().mean().item()

        # Perplexity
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
    """Main training loop."""

    # Parse arguments
    parser = add_clean_start_argument(argparse.ArgumentParser())
    parser.add_argument('--config', type=str, help='Optional config JSON file')
    args = parser.parse_args()

    # Setup output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(__file__).parent.parent / "runs" / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    # Handle clean-start
    handle_clean_start(output_dir, args.clean_start)

    print("=" * 70)
    print("BDH Philosophy Conversational POC v2 - Training with LR Decay")
    print("=" * 70)
    print(f"\nOutput: {output_dir}")
    print(f"Device: {CONFIG['device']}")
    print(f"Model: {CONFIG['model']['n_layer']} iterations × {CONFIG['model']['n_embd']}D × {CONFIG['model']['n_head']} heads")
    print(f"Training: {CONFIG['max_iters']:,} iterations × block_size={CONFIG['block_size']}")
    print(f"Learning Rate: {CONFIG['learning_rate']} → {CONFIG['min_lr']} (decay starts at {CONFIG['lr_decay_start']:,})")
    print(f"Expected time: ~5 hours")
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
        experiment_name="BDH Philosophy Conversational POC v2 (LR Decay)",
        hypothesis="Natural conversational philosophy data drives iteration-depth specialization through Hebbian self-organization, without pedagogical staging or architectural constraints. v2 adds cosine LR decay starting at 30K iterations to prevent late-training instability.",
        architecture_notes="403M parameter model, 12 iterations through shared encoder/decoder. NO Layer 0 constraint - testing natural emergence from data complexity. Cosine LR decay: 1e-4 → 1e-5 from iteration 30K to 58.6K."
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
        dropout=0.1  # Default
    )
    model = BDH(model_config)
    model = model.to(CONFIG['device'])

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"✓ Model: {n_params:,} parameters")

    # Optimizer (LR will be updated each iteration)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])

    # Metrics file
    metrics_file = output_dir / "metrics.jsonl"

    # Checkpoints directory
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    print(f"\n{'='*70}")
    print("Starting Training")
    print(f"{'='*70}\n")

    start_time = time.time()

    for iteration in range(CONFIG['max_iters']):
        iter_start = time.time()

        # Update learning rate
        lr = get_lr(iteration)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        # Get batch
        x, y = get_batch(data, CONFIG['block_size'], CONFIG['device'])

        # Forward pass (BDH returns logits and loss)
        logits, loss = model(x, targets=y)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()

        # Track gradient norm
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

        optimizer.step()

        iter_time = time.time() - iter_start

        # Log metrics
        if iteration % CONFIG['log_interval'] == 0 or iteration == CONFIG['max_iters'] - 1:
            elapsed = time.time() - start_time
            remaining = (CONFIG['max_iters'] - iteration) * (elapsed / (iteration + 1))

            # Compute all metrics
            training_metrics = compute_training_metrics(logits, y, loss.item())
            iteration_metrics = compute_iteration_metrics(model, x)
            hebbian_metrics = compute_hebbian_metrics(model)

            # Combine metrics
            metrics = {
                "iteration": iteration,
                "timestamp": time.time(),
                "elapsed_sec": elapsed,
                "iter_time_ms": iter_time * 1000,
                "learning_rate": lr,  # NEW: Track current LR
                "gradient_norm": grad_norm.item(),
                **training_metrics,
                **iteration_metrics,
                **hebbian_metrics
            }

            # Write to JSONL
            with open(metrics_file, 'a') as f:
                json.dump(metrics, f)
                f.write('\n')

            # Console output
            lr_display = f" | LR: {lr:.2e}" if iteration >= CONFIG['lr_decay_start'] else ""
            print(f"Iter {iteration:6d}/{CONFIG['max_iters']:6d} | "
                  f"Loss: {training_metrics['train_loss']:.4f} | "
                  f"Acc: {training_metrics['train_accuracy']:5.2f}% | "
                  f"Ppl: {training_metrics['perplexity']:7.2f} | "
                  f"GradNorm: {grad_norm.item():.3f}{lr_display} | "
                  f"Time: {iter_time*1000:.1f}ms | "
                  f"ETA: {remaining/3600:.1f}h")

            # Show LR decay milestone
            if iteration == CONFIG['lr_decay_start']:
                print(f"\n{'='*70}")
                print(f"📉 Learning Rate Decay Starting: {CONFIG['learning_rate']:.2e} → {CONFIG['min_lr']:.2e}")
                print(f"{'='*70}\n")

        # Checkpoint
        if iteration % CONFIG['checkpoint_interval'] == 0 and iteration > 0:
            checkpoint_path = checkpoint_dir / f"checkpoint_{iteration:06d}.pt"
            torch.save({
                'iteration': iteration,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': CONFIG,
                'loss': loss.item()
            }, checkpoint_path)
            print(f"\n✓ Checkpoint saved: {checkpoint_path}")

            # Keep only last N checkpoints
            checkpoints = sorted(checkpoint_dir.glob("checkpoint_*.pt"))
            if len(checkpoints) > CONFIG['keep_checkpoints']:
                for old_ckpt in checkpoints[:-CONFIG['keep_checkpoints']]:
                    old_ckpt.unlink()
                    print(f"  Removed old checkpoint: {old_ckpt.name}")
            print()

    # Final checkpoint
    final_checkpoint = checkpoint_dir / "checkpoint_final.pt"
    torch.save({
        'iteration': CONFIG['max_iters'],
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': CONFIG,
        'loss': loss.item()
    }, final_checkpoint)

    total_time = time.time() - start_time

    print(f"\n{'='*70}")
    print("Training Complete!")
    print(f"{'='*70}")
    print(f"Total iterations: {CONFIG['max_iters']:,}")
    print(f"Total time: {total_time/3600:.2f} hours")
    print(f"Final loss: {loss.item():.4f}")
    print(f"Metrics: {metrics_file}")
    print(f"Checkpoints: {checkpoint_dir}")
    print()
    print("Next steps:")
    print("  1. Launch dashboard: python -m src.utils.dashboard_v2.app --port 8081")
    print(f"  2. View experiment: http://localhost:8081")
    print(f"  3. Compare with v1 (no LR decay) to assess stability improvement")
    print(f"  4. Analyze iteration-depth specialization")
    print()

if __name__ == "__main__":
    train()
