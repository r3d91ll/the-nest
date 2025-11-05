#!/usr/bin/env python3
"""
Layer 0 Control Study - Minimal Experiment Runner

This script uses reusable primitives from src/ instead of duplicating code.
All experiment-specific configuration is in YAML files.

Usage:
    python run_experiment.py --config configs/baseline.yaml
    python run_experiment.py --config configs/256limited.yaml
"""

import sys
import argparse
import yaml
import json
import torch
from pathlib import Path
from torch.utils.data import DataLoader

# Add BDH root to path
BDH_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(BDH_ROOT))

# Import reusable primitives from src/
from src.data import Phase3Dataset
from src.models.bdh_instrumented import BDHConfig, InstrumentedBDH
from src.training import CheckpointManager, ConvergenceTracker, MetricsLogger
from src.utils import handle_clean_start, generate_experiment_readme


def load_config(config_path: Path) -> dict:
    """Load YAML configuration."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def create_model_from_config(model_config: dict) -> InstrumentedBDH:
    """Create BDH model from config dictionary."""
    config = BDHConfig(**model_config)
    return InstrumentedBDH(config)


def train(config: dict, clean_start: bool = False):
    """
    Run training experiment using primitives from src/.

    All the heavy lifting (checkpointing, convergence tracking, metrics) is
    handled by reusable modules. This script just orchestrates them.
    """
    # Setup output directory
    output_dir = BDH_ROOT / config['output']['base_dir'] / config['experiment']['name']
    if clean_start:
        handle_clean_start(output_dir, clean_start=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save config to output directory
    config_file = output_dir / "config.json"
    with open(config_file, 'w') as f:
        json.dump(config, f, indent=2)

    # Create dataset
    dataset_cfg = config['dataset']
    dataset = Phase3Dataset(
        db_name=dataset_cfg['db_name'],
        db_user=dataset_cfg['db_user'],
        db_host=dataset_cfg['db_host'],
        sequence_length=dataset_cfg['sequence_length'],
        cache_in_memory=dataset_cfg['cache_in_memory'],
        iteration_order_file=str(BDH_ROOT / dataset_cfg['iteration_order_file'])
    )

    dataloader = DataLoader(
        dataset,
        batch_size=config['training']['batch_size'],
        shuffle=False  # Order from iteration_order_file
    )

    # Create model
    model = create_model_from_config(config['model']).to(f"cuda:{config['training']['device_id']}")

    # Create optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config['training']['learning_rate']
    )

    # Initialize primitives from src/
    checkpoint_mgr = CheckpointManager(
        output_dir=output_dir,
        keep_interval=config['training']['keep_checkpoint_interval']
    )

    convergence_tracker = ConvergenceTracker(
        threshold=config['training']['convergence_threshold'],
        window_size=config['training']['convergence_window'],
        check_start_iteration=config['training']['convergence_check_start']
    )

    metrics_logger = MetricsLogger(output_dir=output_dir)

    # Generate experiment README
    generate_experiment_readme(
        output_dir=output_dir,
        config=config,
        experiment_name=config['experiment']['name'],
        hypothesis=config['experiment']['hypothesis'],
        architecture_notes=f"{config['model']['n_layer']} layers × {config['model']['n_embd']}D × {config['model']['n_head']} heads"
    )

    # Training loop
    print("=" * 80)
    print(f"Layer 0 Control Study: {config['experiment']['name']}")
    print("=" * 80)
    print(f"Hypothesis: {config['experiment']['hypothesis']}")
    print(f"Dataset: {dataset_cfg['db_name']} ({len(dataset):,} samples)")
    print(f"Model: {config['model']['n_layer']} layers × {config['model']['n_embd']}D")
    print(f"Layer 0: {'ENABLED (' + config['model']['layer0_strategy'] + ')' if config['model']['layer0_constraint_enabled'] else 'DISABLED'}")
    print(f"Target: {config['training']['convergence_threshold']*100:.0f}% convergence")
    print("=" * 80)
    print()

    iteration = 0
    max_iters = config['training']['max_iters']
    log_interval = config['training']['log_interval']
    checkpoint_interval = config['training']['checkpoint_interval']

    data_iter = iter(dataloader)

    while iteration < max_iters:
        try:
            inputs, targets = next(data_iter)
        except StopIteration:
            data_iter = iter(dataloader)
            inputs, targets = next(data_iter)

        inputs = inputs.to(f"cuda:{config['training']['device_id']}")
        targets = targets.to(f"cuda:{config['training']['device_id']}")

        # Training step
        optimizer.zero_grad()
        logits, layer_acts = model(inputs)
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)),
            targets.view(-1)
        )
        loss.backward()
        optimizer.step()

        iteration += 1

        # Update convergence tracker
        converged, convergence_pct = convergence_tracker.update(loss.item(), iteration)

        # Log metrics
        if iteration % log_interval == 0 or converged:
            metrics_logger.log(
                iteration=iteration,
                loss=loss.item(),
                lr=config['training']['learning_rate'],
                convergence_pct=convergence_pct,
                layer_activations=layer_acts if layer_acts else None
            )

            print(f"Iteration {iteration:>6} | Loss: {loss.item():.4f} | Convergence: {convergence_pct:.1f}%")

        # Save checkpoint
        if iteration % checkpoint_interval == 0 or converged:
            checkpoint_mgr.save(model, optimizer, iteration, loss.item())

        # Check for convergence
        if converged:
            print()
            print("=" * 80)
            print(f"✓ CONVERGED at iteration {iteration}")
            print(f"  Final convergence: {convergence_pct:.1f}%")
            print(f"  Final loss: {loss.item():.4f}")
            print("=" * 80)
            break

    print()
    print(f"Training complete. Output: {output_dir}")
    print()


def main():
    parser = argparse.ArgumentParser(description='Run Layer 0 Control Study experiment')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to experiment config YAML')
    parser.add_argument('--clean-start', action='store_true',
                        help='Remove existing output directory before starting')

    args = parser.parse_args()

    # Load config (resolve relative to current working directory)
    config_path = Path(args.config)
    if not config_path.is_absolute():
        config_path = Path.cwd() / config_path

    if not config_path.exists():
        print(f"ERROR: Config file not found: {config_path}")
        sys.exit(1)

    config = load_config(config_path)

    # Run training
    train(config, clean_start=args.clean_start)


if __name__ == "__main__":
    main()
