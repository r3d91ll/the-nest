#!/usr/bin/env python3
"""
Layer 0 Control Study: Validating the Primitive Constraint Hypothesis

Compare two models:
- Control: No Layer 0 constraint (all neurons active)
- Experimental: 256 neuron constraint with random top-k selection

This validates whether the Layer 0 constraint improves or degrades learning.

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
sys.path.insert(0, str(Path(__file__).parent))  # layer0_control_study/code
sys.path.insert(0, str(Path(__file__).parent.parent.parent))  # BDH root
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))  # models

from phase3_dataset import Phase3Dataset
from bdh import BDH, BDHConfig

# Import centralized utilities
sys.path.insert(0, '/home/todd/olympus/models/BDH')
from src.utils import (
    add_clean_start_argument,
    handle_clean_start,
    generate_experiment_readme
)


def create_config(strategy='spiral'):
    """
    Create Layer 0 Control Study model configuration.

    Args:
        strategy: 'none' (no constraint), 'random' (256 top-k), or 'spiral' (fixed geometry)
    """
    # Determine if Layer 0 constraint should be enabled
    layer0_enabled = (strategy != 'none')

    return BDHConfig(
        n_layer=12,
        n_embd=1024,
        n_head=16,
        mlp_internal_dim_multiplier=128,
        vocab_size=256,
        layer0_constraint_enabled=layer0_enabled,  # False for 'none', True otherwise
        layer0_strategy=strategy if layer0_enabled else 'random',  # Default to 'random' if disabled
        dropout=0.1
    )


def save_checkpoint(model, optimizer, iteration, loss, output_dir):
    """Save training checkpoint and clean up non-1000-interval checkpoints."""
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

    # Clean up non-1000-interval checkpoints
    # Keep only checkpoints at 1000, 2000, 3000, etc.
    for ckpt_file in checkpoint_dir.glob("checkpoint_iter_*.pt"):
        iter_num = int(ckpt_file.stem.split('_')[-1])
        if iter_num % 1000 != 0:
            ckpt_file.unlink()  # Delete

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


def capture_layer_activations(model, batch_input):
    """
    Capture layer activation statistics for visualization.

    Returns dict with per-layer statistics:
    - mean_activation: Average activation value
    - max_activation: Maximum activation value
    - sparsity: Percentage of zero activations
    """
    activations = {}
    current_layer = [0]  # Use list to allow modification in nested function

    def capture_hook(module, input, output):
        """Hook to capture x_sparse activations"""
        # This hook is registered on encoder, output is x_latent before ReLU
        # We apply ReLU here to get x_sparse
        x_sparse = F.relu(output)

        # Compute statistics
        act_flat = x_sparse.reshape(-1)
        layer_name = f'L{current_layer[0]}'
        activations[layer_name] = {
            'mean': float(act_flat.mean().item()),
            'max': float(act_flat.max().item()),
            'sparsity': float((act_flat == 0).float().mean().item() * 100)
        }
        current_layer[0] += 1

    # We need to modify forward to add hooks, or use a simpler approach
    # Simpler: just run forward and manually track
    model.eval()

    with torch.no_grad():
        C = model.config
        B, T = batch_input.size()
        nh = C.n_head
        D = C.n_embd
        N = D * C.mlp_internal_dim_multiplier // nh

        x = model.embed(batch_input).unsqueeze(1)
        x = model.ln(x)

        # Capture activations at each layer
        for level in range(C.n_layer):
            x_latent = x @ model.encoder
            x_sparse = F.relu(x_latent)

            # Compute statistics for this layer
            act_flat = x_sparse.reshape(-1)
            activations[f'L{level}'] = {
                'mean': float(act_flat.mean().item()),
                'max': float(act_flat.max().item()),
                'sparsity': float((act_flat == 0).float().mean().item() * 100)
            }

            # Continue forward pass using the exact same code as model
            yKV = model.attn(Q=x_sparse, K=x_sparse, V=x)
            yKV = model.ln(yKV)
            y_latent = yKV @ model.encoder_v
            y_sparse = F.relu(y_latent)
            xy_sparse = x_sparse * y_sparse
            xy_sparse = model.drop(xy_sparse)

            # Correct matrix multiplication from actual forward pass
            yMLP = (
                xy_sparse.transpose(1, 2).reshape(B, 1, T, N * nh) @ model.decoder
            )
            y = model.ln(yMLP)
            x = model.ln(x + y)

    model.train()
    return activations


def log_metrics(metrics_file, iteration, loss, lr, elapsed_time, **kwargs):
    """
    Log training metrics to JSONL file for dashboard.

    Args:
        metrics_file: Path to metrics.jsonl
        iteration: Current iteration number
        loss: Training loss
        lr: Learning rate
        elapsed_time: Seconds since training start
        **kwargs: Additional metrics to log (including layer_activations dict)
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

    # Setup output directory with experiment-specific names
    if args.strategy == 'none':
        experiment_name = 'layer0_case_study_baseline'
    else:
        experiment_name = 'layer0_case_study_256Limited'

    output_dir = Path(args.output_dir) / experiment_name
    handle_clean_start(output_dir, args.clean_start)

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = output_dir / "metrics.jsonl"
    config_file = output_dir / "config.json"

    print(f"\n{'='*70}")
    print(f"Layer 0 Control Study - Comprehensive Curriculum")
    print(f"{'='*70}\n")
    print(f"Experiment: {experiment_name}")
    print(f"Output directory: {output_dir}")
    print(f"Layer 0 strategy: {args.strategy}")
    print(f"Max iterations: {args.max_iters:,}")
    print(f"Batch size: {args.batch_size}")
    print(f"Learning rate: {args.lr}")
    print(f"Convergence target: 95%")
    print()

    # Create model with strategy
    config = create_config(strategy=args.strategy)
    model = BDH(config)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    # Determine hypothesis based on strategy
    if args.strategy == 'none':
        hypothesis_str = "No Layer 0 constraint (control baseline)"
        exp_name = "Control (No Constraint)"
    else:
        hypothesis_str = f"Layer 0 constraint ({args.strategy} strategy) improves learning vs unconstrained"
        exp_name = f"Experimental (Random 256)"

    # Save config
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    config_dict = {
        'experiment': experiment_name,
        'version': '2.0',
        'hypothesis': hypothesis_str,
        'timestamp': timestamp,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'max_iters': args.max_iters,
        'checkpoint_interval': args.checkpoint_interval,
        'convergence_target': 0.95,
        'model': {
            'n_layer': config.n_layer,
            'n_embd': config.n_embd,
            'n_head': config.n_head,
            'mlp_internal_dim_multiplier': config.mlp_internal_dim_multiplier,
            'vocab_size': config.vocab_size,
            'layer0_constraint_enabled': config.layer0_constraint_enabled,
            'layer0_strategy': config.layer0_strategy,
            'dropout': config.dropout,
            'parameters': n_params
        },
        'dataset': {
            'source': 'PostgreSQL',
            'db_name': 'bdh_comprehensive_curriculum',
            'iterations': 67575,
            'corpus_size_mb': 50.11,
            'curriculum_levels': 10
        }
    }

    with open(config_file, 'w') as f:
        json.dump(config_dict, f, indent=2)

    # Generate README
    generate_experiment_readme(
        output_dir=output_dir,
        config=config_dict,
        experiment_name=f"Layer 0 Control Study: {exp_name}",
        hypothesis=hypothesis_str,
        architecture_notes=f"{config.n_layer} layers × {config.n_embd}D × {config.n_head} heads (~{n_params:,} params)"
    )

    # Move to device
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{args.device_id}')
    else:
        device = torch.device('cpu')
    print(f"Device: {device}")
    model = model.to(device)

    # Create dataset
    print(f"\nLoading dataset...")
    dataset = Phase3Dataset(
        db_name='bdh_comprehensive_curriculum',
        db_user='todd',
        sequence_length=256,
        cache_in_memory=True,
        iteration_order_file=args.iteration_order_file
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(args.iteration_order_file is None),  # Don't shuffle if using fixed order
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

    # Convergence tracking
    initial_loss = None
    convergence_window = []  # Track recent losses for moving average
    convergence_threshold = 0.95  # 95% convergence
    convergence_check_start = 1000  # Start checking after 1000 iterations
    converged_early = False  # Flag to track if we stopped due to convergence

    print(f"{'Iter':<8} {'Epoch':<6} {'Loss':<10} {'LR':<10} {'Conv%':<8} {'Time':<10}")
    print("-" * 80)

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
            current_loss = loss.item()

            # Convergence tracking
            if initial_loss is None and iteration >= 10:
                # Set baseline after 10 iterations (more stable than first iteration)
                initial_loss = current_loss
                print(f"\n  Baseline loss set: {initial_loss:.4f}\n")

            # Update convergence window (moving average of last 100 losses)
            convergence_window.append(current_loss)
            if len(convergence_window) > 100:
                convergence_window.pop(0)

            # Calculate convergence percentage
            convergence_pct = 0.0
            if initial_loss is not None and initial_loss > 0:
                avg_recent_loss = sum(convergence_window) / len(convergence_window)
                convergence_pct = ((initial_loss - avg_recent_loss) / initial_loss) * 100
                convergence_pct = max(0.0, min(100.0, convergence_pct))  # Clamp 0-100%

            # Check for 95% convergence (auto-stop)
            if iteration >= convergence_check_start and convergence_pct >= (convergence_threshold * 100):
                print(f"\n{'='*80}")
                print(f"✓ 95% CONVERGENCE REACHED at iteration {iteration}")
                print(f"  Initial loss: {initial_loss:.4f}")
                print(f"  Current loss: {avg_recent_loss:.4f}")
                print(f"  Convergence: {convergence_pct:.1f}%")
                print(f"{'='*80}\n")

                # Save final checkpoint
                converged_early = True
                final_checkpoint = save_checkpoint(model, optimizer, iteration, current_loss, output_dir)
                print(f"Final checkpoint: {final_checkpoint}")

                # Log convergence achievement
                log_metrics(
                    metrics_file,
                    iteration=iteration,
                    loss=current_loss,
                    lr=args.lr,
                    elapsed_time=elapsed,
                    epoch=epoch,
                    convergence_pct=convergence_pct,
                    converged=True
                )

                break  # Exit training loop

            # Capture layer activations periodically (every 50 iterations)
            layer_acts = None
            if iteration % 50 == 0:
                layer_acts = capture_layer_activations(model, batch_input)

            # Log metrics
            elapsed = time.time() - start_time
            metrics_kwargs = {
                'epoch': epoch,
                'convergence_pct': convergence_pct
            }
            if layer_acts:
                metrics_kwargs['layer_activations'] = layer_acts

            log_metrics(
                metrics_file,
                iteration=iteration,
                loss=current_loss,
                lr=args.lr,
                elapsed_time=elapsed,
                **metrics_kwargs
            )

            # Print progress
            if iteration % args.print_interval == 0:
                avg_loss = running_loss / args.print_interval
                conv_str = f"{convergence_pct:.1f}%" if initial_loss is not None else "---"
                print(f"{iteration:<8} {epoch:<6} {avg_loss:<10.4f} {args.lr:<10.6f} {conv_str:<8} {elapsed:<10.1f}s")
                running_loss = 0.0

            # Save checkpoint
            if iteration % args.checkpoint_interval == 0:
                checkpoint_path = save_checkpoint(model, optimizer, iteration, loss.item(), output_dir)
                print(f"  → Checkpoint saved: {checkpoint_path.name}")

    # Final checkpoint (only if we didn't already save due to convergence)
    if not converged_early:
        final_checkpoint = save_checkpoint(model, optimizer, iteration, current_loss, output_dir)
        print(f"\n✓ Training complete (max iterations reached)")
        print(f"Final checkpoint: {final_checkpoint}")
    else:
        print(f"\n✓ Training complete (converged at 95%)")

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
    print(f"Final loss: {current_loss:.4f}")
    if converged_early:
        print(f"Convergence: {convergence_pct:.1f}% (stopped early)")
        print(f"Initial loss: {initial_loss:.4f}")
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
        default=1000,
        help='Save checkpoint every N iterations (default: 1000)'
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

    parser.add_argument(
        '--strategy',
        type=str,
        default='spiral',
        choices=['spiral', 'random', 'none'],
        help='Layer 0 neuron strategy: spiral (fixed geometry), random (top-k), or none (default: spiral)'
    )

    parser.add_argument(
        '--iteration-order-file',
        type=str,
        default=None,
        help='Path to fixed iteration order JSON file (default: None, shuffle in DataLoader)'
    )

    parser.add_argument(
        '--device-id',
        type=int,
        default=0,
        help='CUDA device ID (default: 0)'
    )

    # Add clean-start argument
    parser = add_clean_start_argument(parser)

    args = parser.parse_args()

    train(args)


if __name__ == "__main__":
    main()
