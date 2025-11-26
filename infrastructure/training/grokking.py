"""
BDH Grokking Trainer

Standalone grokking training that works with ANY checkpoint.

Usage:
    python -m src.training.grokking \\
        --checkpoint experiments/my_exp/runs/run_123/checkpoints/checkpoint_iter_50000.pt \\
        --config experiments/my_exp/runs/run_123/config.json \\
        --output experiments/my_exp/runs/grokking_from_iter50000_20251105_123456

Design Philosophy:
    - Checkpoint-agnostic: Works with any BDH checkpoint
    - Pedagogy-agnostic: Reuses original experiment's dataset
    - Config-driven: Architecture reconstructed from config.json
    - Auto-stopping: Monitors 5 grokking criteria, stops when ≥3/5 met
"""

import sys
import os
import json
import time
import argparse
import torch
import torch.nn as nn
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional, Tuple
from dataclasses import dataclass

# Add parent directories to path for imports
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from models.bdh import BDH, BDHConfig
from src.training import CheckpointManager, MetricsLogger
from src.utils.dashboard.components.grokking_metrics import (
    detect_gap_collapse,
    detect_plateau_drop,
    detect_sustained_improvement,
    detect_statistical_stability,
    GrokkingThresholds
)


@dataclass
class GrokkingConfig:
    """Configuration for grokking training run."""
    checkpoint_path: Path
    config_path: Path
    output_dir: Path
    gap_threshold: float = 0.05
    drop_threshold: float = 0.30
    stability_threshold: float = 0.02
    stop_score: int = 3  # Stop when ≥3/5 criteria met
    max_iters: int = 100000
    val_interval: int = 10  # Calculate val_loss every N iterations
    checkpoint_interval: int = 500
    print_interval: int = 100
    device: str = "cuda:0"


class GrokkingTrainer:
    """
    Standalone grokking trainer that works with any BDH checkpoint.

    Features:
    - Loads checkpoint and reconstructs model from config.json
    - Reuses original experiment's dataset/pedagogy
    - Monitors 5 grokking criteria every 100 iterations
    - Auto-stops when ≥3/5 criteria met
    - Saves grokked checkpoint and metrics
    """

    def __init__(self, config: GrokkingConfig):
        self.config = config
        self.device = torch.device(config.device if torch.cuda.is_available() else "cpu")

        # Create output directory
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        # Initialize metrics logger
        self.metrics_logger = MetricsLogger(config.output_dir)

        # Initialize checkpoint manager
        self.checkpoint_manager = CheckpointManager(
            config.output_dir,
            keep_interval=config.checkpoint_interval
        )

        # Grokking thresholds
        self.thresholds = GrokkingThresholds(
            gap_threshold=config.gap_threshold,
            drop_threshold=config.drop_threshold,
            stability_threshold=config.stability_threshold
        )

        # History for grokking detection
        self.iteration_history: List[int] = []
        self.train_loss_history: List[float] = []
        self.val_loss_history: List[float] = []

        # Max history length (prevent RAM overflow)
        self.max_history = 10000

    def load_experiment_config(self) -> Dict[str, Any]:
        """Load original experiment config.json"""
        with open(self.config.config_path, 'r') as f:
            return json.load(f)

    def create_model_from_config(self, exp_config: Dict[str, Any]) -> BDH:
        """Reconstruct BDH model from experiment config."""
        model_config = exp_config.get('model', {})

        bdh_config = BDHConfig()
        bdh_config.n_embd = model_config.get('n_embd', 256)
        bdh_config.n_layer = model_config.get('n_layer', 6)
        bdh_config.n_head = model_config.get('n_head', 4)
        bdh_config.vocab_size = model_config.get('vocab_size', 256)
        bdh_config.dropout = model_config.get('dropout', 0.1)
        bdh_config.mlp_internal_dim_multiplier = model_config.get('mlp_internal_dim_multiplier', 128)

        # Layer 0 constraint (if present)
        bdh_config.layer0_constraint_enabled = model_config.get('layer0_constraint_enabled', False)
        bdh_config.layer0_strategy = model_config.get('layer0_strategy', 'spiral')

        model = BDH(bdh_config)
        return model.to(self.device)

    def load_checkpoint(self, model: BDH, exp_config: Dict[str, Any]) -> Tuple[torch.optim.Optimizer, int]:
        """
        Load checkpoint and restore model/optimizer state.

        Returns:
            Tuple of (optimizer, start_iteration)
        """
        checkpoint = torch.load(self.config.checkpoint_path, weights_only=False)

        # Load model state
        model.load_state_dict(checkpoint['model_state_dict'])

        # Recreate optimizer with same LR as original experiment
        lr = exp_config.get('learning_rate', 0.0001)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr)

        # Load optimizer state
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])

        # Get starting iteration
        start_iter = checkpoint.get('iteration', 0)

        print(f"✓ Loaded checkpoint from iteration {start_iter}")
        print(f"  Loss: {checkpoint.get('loss', 'N/A')}")

        return optimizer, start_iter

    def load_dataset(self, exp_config: Dict[str, Any]):
        """
        Load dataset/pedagogy from original experiment.

        This is experiment-specific - we'll need to handle different pedagogies.
        For now, this is a placeholder that experiments can override.
        """
        # TODO: Implement dataset loading based on exp_config['pedagogy']
        # For pedagogical curriculum: load from training-datasets/pedagogies/
        # For other experiments: load respective datasets

        # Placeholder: Return None for now
        # Experiments can pass dataset externally or we implement auto-loading
        raise NotImplementedError(
            "Dataset loading not yet implemented. "
            "Pass dataset to train() method or implement pedagogy-specific loading."
        )

    def calculate_val_loss(self, model: BDH, dataset, batch_size: int = 1, block_size: int = 1024) -> float:
        """
        Calculate validation loss on a batch.

        Args:
            model: BDH model
            dataset: Dataset object with get_batch() method
            batch_size: Batch size (default: 1)
            block_size: Block size (default: 1024)

        Returns:
            Validation loss value
        """
        model.eval()

        with torch.no_grad():
            # Get validation batch
            x, y, _ = dataset.get_batch()
            x = x.to(self.device)
            y = y.to(self.device)

            # Forward pass
            _, loss = model(x, y)
            val_loss = loss.item()

        model.train()
        return val_loss

    def check_grokking_criteria(self) -> Tuple[Dict[str, bool], int]:
        """
        Check all 5 grokking criteria.

        Returns:
            Tuple of (criteria_dict, score)
        """
        if len(self.val_loss_history) < 50:
            # Not enough data yet
            return {}, 0

        criteria = {}

        # 1. Gap Collapse
        criteria['gap_collapse'] = detect_gap_collapse(
            self.train_loss_history,
            self.val_loss_history,
            self.thresholds.gap_threshold
        )

        # 2. Plateau → Drop
        plateau_detected, _, _ = detect_plateau_drop(
            self.val_loss_history,
            self.thresholds.plateau_window,
            self.thresholds.drop_threshold
        )
        criteria['plateau_drop'] = plateau_detected

        # 3. Sustained Improvement
        sustained, _, _, _ = detect_sustained_improvement(
            self.val_loss_history,
            self.thresholds.trend_window
        )
        criteria['sustained_improvement'] = sustained

        # 4. Statistical Stability
        stable, _ = detect_statistical_stability(
            self.val_loss_history,
            self.thresholds.stability_window,
            self.thresholds.stability_threshold
        )
        criteria['statistical_stability'] = stable

        # 5. Cross-Modal Transfer (optional - requires L3 metrics)
        # Skip for now unless experiment provides L3 validation
        # criteria['cross_modal_transfer'] = False

        score = sum(criteria.values())
        return criteria, score

    def train(self, dataset, start_iter: int = 0):
        """
        Main grokking training loop.

        Args:
            dataset: Dataset object with get_batch() method
            start_iter: Starting iteration (from checkpoint)
        """
        # Load experiment config
        exp_config = self.load_experiment_config()

        # Create model
        model = self.create_model_from_config(exp_config)

        # Load checkpoint
        optimizer, checkpoint_iter = self.load_checkpoint(model, exp_config)

        # Override start_iter if provided
        if start_iter == 0:
            start_iter = checkpoint_iter

        # Save grokking config to output
        grokking_config_path = self.config.output_dir / "config.json"
        with open(grokking_config_path, 'w') as f:
            json.dump({
                'experiment': exp_config.get('experiment', 'unknown'),
                'parent_run': self.config.config_path.parent.name,
                'parent_checkpoint': self.config.checkpoint_path.name,
                'grokking': True,
                'grokking_config': {
                    'gap_threshold': self.config.gap_threshold,
                    'drop_threshold': self.config.drop_threshold,
                    'stability_threshold': self.config.stability_threshold,
                    'stop_score': self.config.stop_score,
                    'max_iters': self.config.max_iters,
                    'start_iter': start_iter
                },
                'model': exp_config.get('model', {}),
                'pedagogy': exp_config.get('pedagogy', 'unknown'),
                'batch_size': exp_config.get('batch_size', 1),
                'block_size': exp_config.get('block_size', 1024),
                'learning_rate': exp_config.get('learning_rate', 0.0001)
            }, f, indent=2)

        print(f"\n{'='*80}")
        print("GROKKING TRAINING")
        print(f"{'='*80}")
        print(f"Output: {self.config.output_dir}")
        print(f"Parent checkpoint: {self.config.checkpoint_path.name}")
        print(f"Starting iteration: {start_iter}")
        print(f"Max iterations: {self.config.max_iters}")
        print(f"Device: {self.device}")
        print(f"Model: {exp_config['model']['n_layer']} layers × {exp_config['model']['n_embd']}D × {exp_config['model']['n_head']} heads")
        print(f"\nGrokking Criteria (stop when ≥{self.config.stop_score}/5):")
        print(f"  1. Gap Collapse: < {self.config.gap_threshold}")
        print(f"  2. Plateau → Drop: > {self.config.drop_threshold * 100}%")
        print(f"  3. Sustained Improvement: R² > 0.5")
        print(f"  4. Statistical Stability: CV < {self.config.stability_threshold}")
        print(f"{'='*80}\n")

        model.train()
        start_time = time.time()
        best_grokking_score = 0

        for iter_num in range(start_iter, self.config.max_iters):

            # Training step
            x, y, _ = dataset.get_batch()
            x = x.to(self.device)
            y = y.to(self.device)

            optimizer.zero_grad()
            _, loss = model(x, y)
            loss.backward()

            # Gradient norm
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            optimizer.step()

            train_loss = loss.item()

            # Update history
            self.iteration_history.append(iter_num)
            self.train_loss_history.append(train_loss)

            # Trim history if needed
            if len(self.train_loss_history) > self.max_history:
                self.train_loss_history = self.train_loss_history[-self.max_history:]
                self.iteration_history = self.iteration_history[-self.max_history:]

            # Calculate validation loss periodically
            val_loss = None
            if iter_num % self.config.val_interval == 0:
                val_loss = self.calculate_val_loss(model, dataset)
                self.val_loss_history.append(val_loss)

                # Trim val history
                if len(self.val_loss_history) > self.max_history:
                    self.val_loss_history = self.val_loss_history[-self.max_history:]

            # Check grokking criteria every 100 iterations
            grokking_criteria = None
            grokking_score = None

            if iter_num % 100 == 0 and len(self.val_loss_history) > 50:
                grokking_criteria, grokking_score = self.check_grokking_criteria()

                if grokking_score > best_grokking_score:
                    best_grokking_score = grokking_score

            # Log metrics
            metrics = {
                'iteration': iter_num,
                'train_loss': train_loss,
                'lr': optimizer.param_groups[0]['lr'],
                'gradient_norm': float(grad_norm)
            }

            if val_loss is not None:
                metrics['val_loss'] = val_loss
                metrics['generalization_gap'] = val_loss - train_loss

            if grokking_criteria is not None:
                metrics['grokking_score'] = grokking_score
                metrics['grok_gap_collapse'] = grokking_criteria.get('gap_collapse', False)
                metrics['grok_plateau_drop'] = grokking_criteria.get('plateau_drop', False)
                metrics['grok_sustained_improvement'] = grokking_criteria.get('sustained_improvement', False)
                metrics['grok_statistical_stability'] = grokking_criteria.get('statistical_stability', False)

            self.metrics_logger.log_dict(metrics)

            # Print progress
            if iter_num % self.config.print_interval == 0:
                elapsed = time.time() - start_time
                print(f"[{iter_num:6d}] loss: {train_loss:.4f}", end="")

                if val_loss is not None:
                    gap = val_loss - train_loss
                    print(f" | val: {val_loss:.4f} (gap: {gap:+.4f})", end="")

                if grokking_score is not None:
                    print(f" | grokking: {grokking_score}/4", end="")

                    if grokking_score >= 2:
                        met = [k for k, v in grokking_criteria.items() if v]
                        print(f" ({', '.join(met)})", end="")

                print(f" | {elapsed:.1f}s")

            # Save checkpoint
            if iter_num % self.config.checkpoint_interval == 0:
                self.checkpoint_manager.save(
                    model, optimizer, iter_num, train_loss,
                    metadata={
                        'val_loss': val_loss,
                        'grokking_score': grokking_score
                    }
                )

            # Check for grokking detection (auto-stop)
            if grokking_score is not None and grokking_score >= self.config.stop_score:
                print(f"\n\n{'='*80}")
                print("🎉 GROKKING DETECTED!")
                print(f"{'='*80}")
                print(f"Score: {grokking_score}/4 criteria met")
                print(f"Iteration: {iter_num}")
                print(f"Training time: {(time.time() - start_time) / 3600:.1f} hours")
                print()
                print("Criteria met:")
                for criterion, status in grokking_criteria.items():
                    icon = "✓" if status else "○"
                    print(f"  {icon} {criterion.replace('_', ' ').title()}")
                print(f"\n{'='*80}")

                # Save final checkpoint
                final_checkpoint = self.config.output_dir / "checkpoints" / "checkpoint_grokked.pt"
                torch.save({
                    'iteration': iter_num,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'grokking_score': grokking_score,
                    'grokking_criteria': grokking_criteria,
                    'config': model.config
                }, final_checkpoint)

                print(f"\n✓ Final checkpoint saved: {final_checkpoint.name}")
                print(f"✓ Metrics saved: {self.metrics_logger.metrics_file}")

                break

        else:
            # Max iterations reached without grokking
            print(f"\n{'='*80}")
            print("MAX ITERATIONS REACHED")
            print(f"{'='*80}")
            print(f"Best grokking score: {best_grokking_score}/4")
            print(f"Training stopped at iteration {self.config.max_iters}")
            print(f"{'='*80}\n")


def main():
    """CLI entry point for grokking training."""
    parser = argparse.ArgumentParser(description="BDH Grokking Trainer")

    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to checkpoint file (e.g., checkpoint_iter_50000.pt)')
    parser.add_argument('--config', type=str, required=True,
                        help='Path to experiment config.json')
    parser.add_argument('--output', type=str, required=True,
                        help='Output directory for grokking run')
    parser.add_argument('--gap-threshold', type=float, default=0.05,
                        help='Generalization gap threshold (default: 0.05)')
    parser.add_argument('--drop-threshold', type=float, default=0.30,
                        help='Plateau drop threshold (default: 0.30)')
    parser.add_argument('--stability-cv', type=float, default=0.02,
                        help='Stability coefficient of variation threshold (default: 0.02)')
    parser.add_argument('--stop-score', type=int, default=3,
                        help='Stop when this many criteria met (default: 3)')
    parser.add_argument('--max-iters', type=int, default=100000,
                        help='Maximum training iterations (default: 100000)')
    parser.add_argument('--device', type=str, default='cuda:0',
                        help='Training device (default: cuda:0)')
    parser.add_argument('--dataset', type=str, default=None,
                        help='Dataset path (if not auto-loaded from config)')

    args = parser.parse_args()

    # Create grokking config
    grokking_config = GrokkingConfig(
        checkpoint_path=Path(args.checkpoint),
        config_path=Path(args.config),
        output_dir=Path(args.output),
        gap_threshold=args.gap_threshold,
        drop_threshold=args.drop_threshold,
        stability_threshold=args.stability_cv,
        stop_score=args.stop_score,
        max_iters=args.max_iters,
        device=args.device
    )

    # Create trainer
    trainer = GrokkingTrainer(grokking_config)

    # Load dataset (for now, experiments must pass dataset externally)
    # TODO: Implement auto-loading based on config['pedagogy']
    if args.dataset:
        # Load dataset from path
        raise NotImplementedError("Dataset auto-loading not yet implemented")
    else:
        print("\n⚠️  Dataset loading not yet implemented.")
        print("For now, import this module and call trainer.train(dataset) directly.")
        print("Auto-loading from config['pedagogy'] coming soon.\n")
        return

    # Start training
    # trainer.train(dataset)


if __name__ == '__main__':
    main()
