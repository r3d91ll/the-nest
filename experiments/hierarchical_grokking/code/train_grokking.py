#!/usr/bin/env python3
"""
Hierarchical Grokking: Curriculum Cycling on Converged Models

Resume training from converged checkpoints and cycle through curriculum
to induce grokking behavior.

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
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent))

from experiments.phase3_hierarchical_curriculum.phase3_dataset import Phase3Dataset
from bdh import BDH, BDHConfig

# Import centralized utilities
from src.utils import (
    add_clean_start_argument,
    handle_clean_start,
    generate_experiment_readme
)

# Import grokking detector
from grokking_detector import GrokkingDetector


def load_checkpoint(checkpoint_path, device):
    """
    Load checkpoint and return model, optimizer, starting iteration.

    Returns:
        model: BDH model with loaded weights
        start_iteration: Iteration to resume from (checkpoint_iter + 1)
        checkpoint_config: Model configuration from checkpoint
        checkpoint_loss: Loss at checkpoint
    """
    print(f"Loading checkpoint: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    config = checkpoint['config']
    if isinstance(config, dict):
        config = BDHConfig(**config)

    model = BDH(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    start_iteration = checkpoint['iteration'] + 1  # Resume from next iteration
    checkpoint_loss = checkpoint.get('loss', 0.0)

    print(f"  Model: {config.n_layer}L × {config.n_embd}D × {config.n_head}H")
    print(f"  Checkpoint iteration: {checkpoint['iteration']:,}")
    print(f"  Checkpoint loss: {checkpoint_loss:.4f}")
    print(f"  Resuming from iteration: {start_iteration:,}")

    return model, start_iteration, config, checkpoint_loss


def save_checkpoint(model, optimizer, iteration, cycle, loss, output_dir, grokking_state):
    """Save training checkpoint with grokking metadata."""
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)

    checkpoint_path = checkpoint_dir / f"checkpoint_iter_{iteration}_cycle_{cycle}.pt"

    torch.save({
        'iteration': iteration,
        'cycle': cycle,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'config': model.config,
        'grokking_detected': grokking_state.grokking_detected,
        'grokking_cycle': grokking_state.grokking_cycle,
    }, checkpoint_path)

    # Also save as latest
    latest_path = checkpoint_dir / "checkpoint_latest.pt"
    torch.save({
        'iteration': iteration,
        'cycle': cycle,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
        'config': model.config,
        'grokking_detected': grokking_state.grokking_detected,
        'grokking_cycle': grokking_state.grokking_cycle,
    }, latest_path)

    return checkpoint_path


def capture_layer_activations(model, batch_input):
    """
    Capture layer activation statistics for grokking detection.

    Returns dict with per-layer active neuron counts:
    {0: 5600000, 1: 7800000, ...}
    """
    activations = {}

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

            # Apply Layer 0 constraint if enabled
            if level == 0 and C.layer0_constraint_enabled:
                if C.layer0_strategy == "spiral" and model.layer0_spiral_positions is not None:
                    mask = torch.zeros_like(x_sparse)
                    mask[..., model.layer0_spiral_positions] = 1.0
                    x_sparse = x_sparse * mask
                elif C.layer0_strategy == "random":
                    # Top-k selection
                    k = 256
                    topk_values, topk_indices = torch.topk(x_sparse, k, dim=-1)
                    mask = torch.zeros_like(x_sparse)
                    mask.scatter_(-1, topk_indices, 1.0)
                    x_sparse = x_sparse * mask

            # Count active neurons for this layer
            act_flat = x_sparse.reshape(-1)
            active_count = (act_flat > 0).sum().item()
            activations[level] = active_count

            # Continue forward pass
            yKV = model.attn(Q=x_sparse, K=x_sparse, V=x)
            yKV = model.ln(yKV)
            y_latent = yKV @ model.encoder_v
            y_sparse = F.relu(y_latent)
            xy_sparse = x_sparse * y_sparse
            xy_sparse = model.drop(xy_sparse)

            yMLP = (
                xy_sparse.transpose(1, 2).reshape(B, 1, T, N * nh) @ model.decoder
            )
            y = model.ln(yMLP)
            x = model.ln(x + y)

    model.train()
    return activations


def log_metrics(metrics_file, iteration, cycle, loss, lr, elapsed_time, grokking_info, **kwargs):
    """
    Log training metrics to JSONL file for dashboard.

    Args:
        metrics_file: Path to metrics.jsonl
        iteration: Current iteration number (absolute)
        cycle: Current cycle number
        loss: Training loss
        lr: Learning rate
        elapsed_time: Seconds since training start
        grokking_info: Dict from GrokkingDetector.update()
        **kwargs: Additional metrics (layer_activations, etc.)
    """
    metrics = {
        'iteration': iteration,
        'cycle': cycle,
        'timestamp': time.time(),
        'loss': float(loss),
        'lr': lr,
        'elapsed_time': elapsed_time,
        **grokking_info,
        **kwargs
    }

    with open(metrics_file, 'a') as f:
        json.dump(metrics, f)
        f.write('\n')


def train(args):
    """Main grokking training loop."""

    # Setup output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    strategy_name = args.strategy if args.strategy else "unknown"
    output_dir = Path(args.output_dir) / f"{strategy_name}_grokking_{timestamp}"
    handle_clean_start(output_dir, args.clean_start)

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_file = output_dir / "metrics.jsonl"
    config_file = output_dir / "config.json"

    print(f"\n{'='*70}")
    print(f"Hierarchical Grokking: Curriculum Cycling")
    print(f"{'='*70}\n")
    print(f"Output directory: {output_dir}")
    print(f"Strategy: {strategy_name}")
    print(f"Max cycles: {args.max_cycles}")
    print()

    # Device
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{args.device_id}')
    else:
        device = torch.device('cpu')
    print(f"Device: {device}")

    # Load checkpoint
    model, start_iteration, config, checkpoint_loss = load_checkpoint(
        Path(args.checkpoint), device
    )

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}\n")

    # Calculate convergence from checkpoint (estimate)
    # Assume loss started around 5.7 (typical for BDH byte-level)
    initial_loss_estimate = 5.7
    checkpoint_convergence = ((initial_loss_estimate - checkpoint_loss) / initial_loss_estimate) * 100

    print(f"Checkpoint convergence (estimated): {checkpoint_convergence:.1f}%\n")

    # Initialize grokking detector
    detector = GrokkingDetector(
        baseline_loss=checkpoint_loss,
        baseline_convergence=checkpoint_convergence
    )

    # Save config
    config_dict = {
        'experiment': 'hierarchical_grokking',
        'version': '1.0',
        'hypothesis': 'Curriculum cycling on converged models induces grokking',
        'timestamp': timestamp,
        'batch_size': args.batch_size,
        'learning_rate': args.lr,
        'max_cycles': args.max_cycles,
        'checkpoint_interval': args.checkpoint_interval,
        'starting_checkpoint': str(args.checkpoint),
        'starting_iteration': start_iteration,
        'baseline_loss': checkpoint_loss,
        'baseline_convergence': checkpoint_convergence,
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
            'db_name': 'bdh_phase3_pretraining',
            'iterations_per_cycle': 10000,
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
        experiment_name="Hierarchical Grokking: Curriculum Cycling",
        hypothesis=f"Curriculum cycling on {strategy_name} strategy induces grokking beyond {checkpoint_convergence:.1f}% baseline",
        architecture_notes=f"{config.n_layer} layers × {config.n_embd}D × {config.n_head} heads (~{n_params:,} params)"
    )

    # Create dataset
    print(f"Loading dataset...")
    dataset = Phase3Dataset(
        db_name='bdh_phase3_pretraining',
        db_user='todd',
        sequence_length=256,
        cache_in_memory=True,
        iteration_order_file=args.iteration_order_file
    )

    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,  # Always use fixed order for grokking
        num_workers=0,
        drop_last=True
    )

    # Optimizer (reset momentum for fresh grokking)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=0.1
    )

    # Training loop
    print(f"\n{'='*70}")
    print(f"Starting grokking training (curriculum cycling)...")
    print(f"{'='*70}\n")

    model.train()
    iteration = start_iteration
    running_loss = 0.0
    start_time = time.time()

    # Calculate starting cycle
    start_cycle = iteration // 10000

    print(f"{'Iter':<10} {'Cycle':<7} {'Loss':<10} {'Conv%':<8} {'Grok':<6} {'Criteria':<10} {'Time':<10}")
    print("-" * 90)

    # Cycle through curriculum
    for cycle in range(start_cycle, args.max_cycles):
        epoch_start = iteration

        for batch_input, batch_target in dataloader:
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

            # Capture layer activations periodically (every 50 iterations)
            layer_acts = None
            if iteration % 50 == 0:
                layer_acts = capture_layer_activations(model, batch_input)

            # Calculate convergence (relative to initial estimate)
            convergence_pct = ((initial_loss_estimate - current_loss) / initial_loss_estimate) * 100
            convergence_pct = max(0.0, min(100.0, convergence_pct))

            # Update grokking detector
            grokking_info = detector.update(
                iteration=iteration,
                cycle=cycle,
                loss=current_loss,
                convergence=convergence_pct,
                layer_activations=layer_acts
            )

            # Log metrics
            elapsed = time.time() - start_time
            metrics_kwargs = {}
            if layer_acts:
                metrics_kwargs['layer_activations'] = layer_acts

            log_metrics(
                metrics_file,
                iteration=iteration,
                cycle=cycle,
                loss=current_loss,
                lr=args.lr,
                elapsed_time=elapsed,
                grokking_info=grokking_info,
                convergence_pct=convergence_pct,
                **metrics_kwargs
            )

            # Print progress
            if iteration % args.print_interval == 0:
                avg_loss = running_loss / args.print_interval
                grok_str = "✓" if grokking_info['grokking_detected'] else "—"
                criteria_str = f"{grokking_info['criteria_met']}/5"
                print(
                    f"{iteration:<10} {cycle:<7} {avg_loss:<10.4f} {convergence_pct:<8.1f} "
                    f"{grok_str:<6} {criteria_str:<10} {elapsed:<10.1f}s"
                )
                running_loss = 0.0

            # Save checkpoint
            if iteration % args.checkpoint_interval == 0:
                checkpoint_path = save_checkpoint(
                    model, optimizer, iteration, cycle, current_loss, output_dir, detector.state
                )
                print(f"  → Checkpoint saved: {checkpoint_path.name}")

            iteration += 1

            # Check if we've completed this cycle
            if iteration >= (cycle + 1) * 10000:
                break

        # Cycle completed - check for stopping
        print(f"\nCycle {cycle} completed ({iteration - epoch_start} iterations)")

        if grokking_info['grokking_detected'] and detector.state.grokking_cycle == cycle:
            print(f"\n{'='*70}")
            print(detector.summary())
            print(f"{'='*70}\n")

        if grokking_info['should_stop']:
            print(f"\n{'='*70}")
            print(f"✓ STOPPING: Plateau detected ({grokking_info['cycles_without_improvement']} cycles without improvement)")
            print(f"{'='*70}\n")

            # Save final checkpoint
            final_checkpoint = save_checkpoint(
                model, optimizer, iteration, cycle, current_loss, output_dir, detector.state
            )
            print(f"Final checkpoint: {final_checkpoint}")
            break

    # Close dataset
    dataset.close()

    # Print summary
    total_time = time.time() - start_time
    final_convergence = ((initial_loss_estimate - current_loss) / initial_loss_estimate) * 100

    print(f"\n{'='*70}")
    print(f"Grokking Training Summary")
    print(f"{'='*70}")
    print(f"Total iterations: {iteration - start_iteration:,}")
    print(f"Total cycles: {cycle - start_cycle + 1}")
    print(f"Total time: {total_time/60:.2f} minutes")
    print(f"Avg time per iteration: {total_time/(iteration - start_iteration)*1000:.2f}ms")
    print(f"Baseline loss: {checkpoint_loss:.4f}")
    print(f"Final loss: {current_loss:.4f}")
    print(f"Baseline convergence: {checkpoint_convergence:.1f}%")
    print(f"Final convergence: {final_convergence:.1f}%")
    print(f"Convergence improvement: {final_convergence - checkpoint_convergence:+.1f}%")

    if detector.state.grokking_detected:
        print(f"\n🎉 GROKKING DETECTED at Cycle {detector.state.grokking_cycle}")
    else:
        print(f"\n❌ No grokking detected")

    print(f"\nOutput directory: {output_dir}")
    print(f"{'='*70}\n")


def main():
    parser = argparse.ArgumentParser(
        description="Hierarchical Grokking: Curriculum Cycling on Converged Models"
    )

    parser.add_argument(
        '--checkpoint',
        type=str,
        required=True,
        help='Path to converged checkpoint to resume from'
    )

    parser.add_argument(
        '--strategy',
        type=str,
        required=True,
        choices=['spiral', 'random'],
        help='Layer 0 strategy (must match checkpoint): spiral or random'
    )

    parser.add_argument(
        '--max-cycles',
        type=int,
        default=50,
        help='Maximum number of curriculum cycles (default: 50)'
    )

    parser.add_argument(
        '--batch-size',
        type=int,
        default=1,
        help='Batch size (default: 1 for 403M params)'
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
        default='../runs',
        help='Output directory for runs (default: ../runs/)'
    )

    parser.add_argument(
        '--iteration-order-file',
        type=str,
        default='../data/iteration_order.json',
        help='Path to fixed iteration order JSON file'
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
