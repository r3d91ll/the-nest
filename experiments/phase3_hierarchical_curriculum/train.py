#!/usr/bin/env python3
"""
Phase 3: Hierarchical Curriculum Pre-Training

Train BDH model on PostgreSQL-backed hierarchical curriculum with:
- Layer 0 primitive constraint (256 center neurons)
- Biomimetic arithmetic primitive (×, -, +, ÷ cycling)
- Character-level foundational skills

Created: 2025-11-04
"""

import argparse
import json
import time
from pathlib import Path
from datetime import datetime
import sys

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Add parent directories to path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from phase3_dataset import Phase3Dataset
from bdh import BDH, BDHConfig

# Import centralized utilities
sys.path.insert(0, '/home/todd/olympus/models/BDH')
from src.utils import (
    add_clean_start_argument,
    handle_clean_start,
    generate_experiment_readme
)


def create_config():
    """Create Phase 3 model configuration."""
    return BDHConfig(
        n_layer=6,
        n_embd=256,
        n_head=4,
        mlp_internal_dim_multiplier=128,
        vocab_size=256,
        layer0_constraint_enabled=True,  # BRAINSTEM CONSTRAINT ON
        dropout=0.1
    )


def save_checkpoint(model, optimizer, iteration, loss, output_dir):
    """Save training checkpoint."""
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    checkpoint_path = checkpoint_dir / f"checkpoint_iter_{iteration}.pt"

    torch.save({
        'iteration': iteration,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'config': model.config
    }, checkpoint_path)

    # Also save as latest
    latest_path = checkpoint_dir / "checkpoint_latest.pt"
    torch.save({
        'iteration': iteration,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'config': model.config
    }, latest_path)

    return checkpoint_path


def log_metrics(metrics_file, iteration, loss, lr, elapsed_time, **kwargs):
    """
    Log training metrics to JSONL file for dashboard.

    Args:
        metrics_file: Path to metrics.jsonl
        iteration: Current iteration number
        loss: Training loss
        lr: Learning rate
        elapsed_time: Seconds since training start
        **kwargs: Additional metrics to log
    """
    metrics = {
        'iteration': iteration,
        'timestamp': time.time(),
        'loss': float(loss),
        'lr': lr,
        'elapsed_time': elapsed_time,
        **kwargs
    }

    with open(metrics_file, 'a') as f:
        json.dump(metrics, f)
        f.write('\n')


def train(args):
    """Main training loop."""

    # Setup output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir) / f"run_{timestamp}"
    handle_clean_start(output_dir, args.clean_start)

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = output_dir / "metrics.jsonl"
    config_file = output_dir / "config.json"

    print(f"\n{'='*70}")
    print(f"Phase 3: Hierarchical Curriculum Pre-Training")
    print(f"{'='*70}\n")
    print(f"Output directory: {output_dir}")
    print(f"Layer 0 constraint: ENABLED (256 center neurons)")
    print(f"Max iterations: {args.max_iters:,}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print()

    # Create model
    config = create_config()
    model = BDH(config)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # Save config
    config_dict = {
        'experiment': 'phase3_hierarchical_curriculum',
        'version': '1.0',
        'hypothesis': 'Layer 0 constraint + hierarchical curriculum → primitive-driven learning',
        'timestamp': timestamp,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'max_iters': args.max_iters,
        'checkpoint_interval': args.checkpoint_interval,
        'model': {
            'n_layer': config.n_layer,
            'n_embd': config.n_embd,
            'n_head': config.n_head,
            'mlp_internal_dim_multiplier': config.mlp_internal_dim_multiplier,
            'vocab_size': config.vocab_size,
            'layer0_constraint_enabled': config.layer0_constraint_enabled,
            'dropout': config.dropout,
            'parameters': n_params
        },
        'dataset': {
            'source': 'PostgreSQL',
            'db_name': 'bdh_phase3_pretraining',
            'iterations': 10000,
            'corpus_size_mb': 27,
            'documents': 72
        }
    }

    with open(config_file, 'w') as f:
        json.dump(config_dict, f, indent=2)

    # Generate README
    generate_experiment_readme(
        output_dir=output_dir,
        config=config_dict,
        experiment_name="Phase 3: Hierarchical Curriculum Pre-Training",
        hypothesis="Layer 0 primitive constraint (256 center neurons) + biomimetic arithmetic → compositional emergence",
        architecture_notes=f"{config.n_layer} layers × {config.n_embd}D × {config.n_head} heads (~{n_params:,} params)"
    )

    # Move to device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    model = model.to(device)

    # Create dataset
    print(f"\nLoading dataset...")
    dataset = Phase3Dataset(
        db_name='bdh_phase3_pretraining',
        db_user='todd',
        sequence_length=256,
        cache_in_memory=True
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # PostgreSQL connection not picklable
        drop_last=True
    )

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.1
    )

    # Training loop
    print(f"\n{'='*70}")
    print(f"Starting training...")
    print(f"{'='*70}\n")

    model.train()
    iteration = 0
    epoch = 0
    running_loss = 0.0
    start_time = time.time()

    print(f"{'Iter':<8} {'Epoch':<6} {'Loss':<10} {'LR':<10} {'Time':<10}")
    print("-" * 70)

    while iteration < args.max_iters:
        epoch += 1

        for batch_input, batch_target in dataloader:
            if iteration >= args.max_iters:
                break

            iteration += 1

            # Move to device
            batch_input = batch_input.to(device)
            batch_target = batch_target.to(device)

            # Forward pass
            optimizer.zero_grad()
            logits, loss = model(batch_input, batch_target)

            # Backward pass
            loss.backward()
            optimizer.step()

            # Track loss
            running_loss += loss.item()

            # Log metrics
            elapsed = time.time() - start_time
            log_metrics(
                metrics_file,
                iteration=iteration,
                loss=loss.item(),
                lr=args.lr,
                elapsed_time=elapsed,
                epoch=epoch
            )

            # Print progress
            if iteration % args.print_interval == 0:
                avg_loss = running_loss / args.print_interval
                print(f"{iteration:<8} {epoch:<6} {avg_loss:<10.4f} {args.lr:<10.6f} {elapsed:<10.1f}s")
                running_loss = 0.0

            # Save checkpoint
            if iteration % args.checkpoint_interval == 0:
                checkpoint_path = save_checkpoint(model, optimizer, iteration, loss.item(), output_dir)
                print(f"  → Checkpoint saved: {checkpoint_path.name}")

    # Final checkpoint
    final_checkpoint = save_checkpoint(model, optimizer, iteration, loss.item(), output_dir)
    print(f"\n✓ Training complete")
    print(f"Final checkpoint: {final_checkpoint}")

    # Close dataset
    dataset.close()

    # Print summary
    total_time = time.time() - start_time
    print(f"\n{'='*70}")
    print(f"Training Summary")
    print(f"{'='*70}")
    print(f"Total iterations: {iteration:,}")
    print(f"Total epochs: {epoch}")
    print(f"Total time: {total_time/60:.2f} minutes")
    print(f"Avg time per iteration: {total_time/iteration*1000:.2f}ms")
    print(f"Final loss: {loss.item():.4f}")
    print(f"Output directory: {output_dir}")
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Phase 3: Hierarchical Curriculum Pre-Training"
    )

    parser.add_argument(
        '--max-iters',
        type=int,
        default=100000,
        help='Maximum training iterations (default: 100,000)'
    )

    parser.add_argument(
        '--batch-size',
        type=int,
        default=32,
        help='Batch size (default: 32)'
    )

    parser.add_argument(
        '--lr',
        type=float,
        default=3e-4,
        help='Learning rate (default: 3e-4)'
    )

    parser.add_argument(
        '--checkpoint-interval',
        type=int,
        default=5000,
        help='Save checkpoint every N iterations (default: 5000)'
    )

    parser.add_argument(
        '--print-interval',
        type=int,
        default=100,
        help='Print progress every N iterations (default: 100)'
    )

    parser.add_argument(
        '--output-dir',
        type=str,
        default='runs',
        help='Output directory for runs (default: runs/)'
    )

    # Add clean-start argument
    parser = add_clean_start_argument(parser)

    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
