#!/usr/bin/env python3
"""
BDH Training Script Template

This is the canonical template for ALL BDH training scripts.
It includes all necessary infrastructure for:
- Pydantic schema integration (metrics validation)
- Dashboard integration (auto-discovery, live monitoring)
- GPU metrics collection
- Hebbian norms tracking
- Gradient tracking
- Performance monitoring (iterations/sec)
- Sequential block processing (standard for BDH)

USAGE:
1. Copy this template to your experiment's code/ directory
2. Customize the sections marked with "# CUSTOMIZE:"
3. Leave infrastructure sections unchanged
4. Run with: python train.py --clean-start

The template handles:
✓ Pydantic TrainingMetrics schema
✓ GPU auto-detection and monitoring
✓ Metrics logged every 10 iterations (dashboard-friendly)
✓ Sequential block processing (for dataset embedding)
✓ Convergence detection
✓ Checkpoint saving
✓ Config auto-generation
"""

import sys
import json
import time
import gc
import argparse
from pathlib import Path
from datetime import datetime
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import subprocess

# Add BDH root to path
BDH_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(BDH_ROOT))

from bdh import BDH, BDHConfig
from src.schemas import TrainingMetrics

# ============================================================================
# CUSTOMIZE: Experiment Configuration
# ============================================================================

CONFIG = {
    "experiment": "YOUR_EXPERIMENT_NAME",  # CUSTOMIZE: e.g., "BDH_v8_MyExperiment"
    "version": "1.0",                      # CUSTOMIZE: Experiment version
    "hypothesis": "YOUR HYPOTHESIS HERE",   # CUSTOMIZE: What are you testing?

    # Model architecture (CUSTOMIZE if needed)
    "model": {
        "n_embd": 1024,        # Embedding dimension
        "n_layer": 6,          # Number of layers
        "n_head": 16,          # Number of attention heads
        "vocab_size": 256,     # Byte-level (0-255)
        "dropout": 0.1,
        "mlp_internal_dim_multiplier": 128,
    },

    # Training hyperparameters (CUSTOMIZE)
    "batch_size": 1,
    "block_size": 2048,        # Context window
    "learning_rate": 1e-7,     # CUSTOMIZE: Adjust for your experiment
    "max_grad_norm": 1.0,
    "device": "cuda",          # Auto-set based on CUDA_VISIBLE_DEVICES
    "use_amp": False,
    "use_data_parallel": False,

    # Training parameters (CUSTOMIZE)
    "max_iters": 100000,       # Maximum iterations
    "min_iterations": 10000,   # Minimum before allowing early stop
    "convergence_window": 5000,
    "convergence_threshold": 0.1,
    "dataset_path": "PATH_TO_YOUR_DATASET.txt",  # CUSTOMIZE

    # Logging (KEEP THESE - dashboard integration)
    "log_interval": 10,        # Print to console every 10 iterations
    "checkpoint_interval": 10000,
    "eval_interval": 10,       # Save metrics every 10 iterations (dashboard needs this)
}

# Output directories (auto-generated)
RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_DIR = Path(__file__).parent.parent / "runs" / RUN_TIMESTAMP
CHECKPOINT_DIR = Path(__file__).parent.parent / "checkpoints"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================================
# Infrastructure: GPU Monitoring (DO NOT MODIFY)
# ============================================================================

def get_gpu_metrics():
    """Get GPU utilization, memory, and temperature for all GPUs"""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=index,utilization.gpu,memory.used,temperature.gpu',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=2
        )

        metrics = {}
        for line in result.stdout.strip().split('\n'):
            if line:
                parts = line.split(', ')
                if len(parts) == 4:
                    gpu_id = int(parts[0])
                    metrics[f'gpu{gpu_id}_util'] = float(parts[1])
                    metrics[f'gpu{gpu_id}_mem_used'] = float(parts[2])
                    metrics[f'gpu{gpu_id}_temp'] = float(parts[3])

        return metrics
    except Exception:
        return {}


# ============================================================================
# Infrastructure: Dataset Loading (MODIFY AS NEEDED)
# ============================================================================

def load_dataset(path):
    """Load byte-level dataset"""
    with open(path, 'rb') as f:
        data = f.read()
    return torch.tensor(list(data), dtype=torch.long)


# ============================================================================
# Infrastructure: Convergence Detection (DO NOT MODIFY)
# ============================================================================

class ConvergenceDetector:
    """Detect loss convergence for early stopping"""

    def __init__(self, window=5000, threshold=0.1, min_iterations=10000):
        self.window = window
        self.threshold = threshold
        self.min_iterations = min_iterations
        self.loss_history = deque(maxlen=window)
        self.iteration = 0

    def update(self, loss):
        """Update with new loss value"""
        self.loss_history.append(loss)
        self.iteration += 1

    def check_convergence(self):
        """
        Check if training has converged.

        Returns:
            converged (bool): True if converged
            info (dict): Diagnostic information
        """
        if self.iteration < self.min_iterations:
            return False, {
                'reason': 'min_iterations_not_reached',
                'iterations': self.iteration,
                'min_required': self.min_iterations
            }

        if len(self.loss_history) < self.window:
            return False, {
                'reason': 'insufficient_history',
                'history_size': len(self.loss_history),
                'window_size': self.window
            }

        # Calculate improvement over window
        first_half = list(self.loss_history)[:self.window//2]
        second_half = list(self.loss_history)[self.window//2:]

        avg_first = sum(first_half) / len(first_half)
        avg_second = sum(second_half) / len(second_half)

        improvement = (avg_first - avg_second) / avg_first

        converged = improvement < self.threshold

        return converged, {
            'improvement': improvement,
            'threshold': self.threshold,
            'avg_first_half': avg_first,
            'avg_second_half': avg_second,
            'converged': converged
        }


# ============================================================================
# CUSTOMIZE: Main Training Loop
# ============================================================================

def train(model, optimizer, dataset, config, device):
    """
    Main training loop.

    CUSTOMIZE THIS FUNCTION for your specific experiment.
    The infrastructure (metrics, GPU tracking, etc.) is already included.
    """
    print(f"\n{'='*80}")
    print("TRAINING")
    print(f"{'='*80}")
    print(f"Dataset: {config['dataset_path']}")
    print(f"Max iterations: {config['max_iters']:,}")
    print(f"Model on device: {next(model.parameters()).device}")
    print(f"{'='*80}\n")

    model.train()

    # Convergence detection
    convergence = ConvergenceDetector(
        window=config['convergence_window'],
        threshold=config['convergence_threshold'],
        min_iterations=config['min_iterations']
    )

    # Metrics logging
    metrics_file = OUTPUT_DIR / "metrics.jsonl"

    # Sequential processing state
    num_blocks = len(dataset) // config['block_size']
    current_block = 0

    # Timing for iterations/sec
    iter_times = deque(maxlen=100)  # Track last 100 iterations

    # Training loop
    for iteration in range(config['max_iters']):
        iteration_start = time.time()

        # ====================================================================
        # CUSTOMIZE: Data Loading
        # ====================================================================
        # Get batch (SEQUENTIAL block processing - standard for BDH)
        start_idx = current_block * config['block_size']
        end_idx = start_idx + config['block_size'] + 1

        if end_idx > len(dataset):
            # Wrap around to beginning
            current_block = 0
            start_idx = 0
            end_idx = config['block_size'] + 1

        x = dataset[start_idx:start_idx + config['block_size']].unsqueeze(0).to(device)
        y = dataset[start_idx + 1:end_idx].unsqueeze(0).to(device)

        # Move to next block
        current_block += 1

        # ====================================================================
        # CUSTOMIZE: Forward Pass
        # ====================================================================
        logits, _ = model(x)

        # Compute loss
        B, T, C = logits.shape
        logits_flat = logits.view(B * T, C)
        y_flat = y.view(B * T)
        loss = F.cross_entropy(logits_flat, y_flat)

        # ====================================================================
        # Infrastructure: Backward Pass (DO NOT MODIFY)
        # ====================================================================
        optimizer.zero_grad()
        loss.backward()

        # Gradient clipping (and capture norm)
        grad_norm = None
        if config['max_grad_norm'] is not None:
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), config['max_grad_norm']).item()

        optimizer.step()

        # Track iteration time
        iter_times.append(time.time() - iteration_start)

        # Update convergence detector
        convergence.update(loss.item())

        # ====================================================================
        # Infrastructure: Logging (DO NOT MODIFY)
        # ====================================================================
        if iteration % config['log_interval'] == 0:
            # Calculate metrics
            preds = logits_flat.argmax(dim=-1)
            accuracy = (preds == y_flat).float().mean().item() * 100

            print(f"Iter {iteration:5d} | Loss: {loss.item():.4f} | Acc: {accuracy:.2f}%")

        # ====================================================================
        # Infrastructure: Metrics Saving (DO NOT MODIFY)
        # ====================================================================
        if iteration % config['eval_interval'] == 0:
            preds = logits_flat.argmax(dim=-1)
            accuracy = (preds == y_flat).float().mean().item() * 100

            # Calculate iterations per second
            iters_per_sec = 1.0 / (sum(iter_times) / len(iter_times)) if iter_times else None

            # Get GPU metrics
            gpu_metrics = get_gpu_metrics()

            # Compute Hebbian norms (if model has them)
            hebbian_encoder_norm = model.hebbian_encoder.norm().item() if hasattr(model, 'hebbian_encoder') else None
            hebbian_decoder_norm = model.hebbian_decoder.norm().item() if hasattr(model, 'hebbian_decoder') else None
            hebbian_encoder_v_norm = model.hebbian_encoder_v.norm().item() if hasattr(model, 'hebbian_encoder_v') else None

            # Use Pydantic schema for metrics (ensures dashboard compatibility)
            metrics = TrainingMetrics(
                iteration=iteration,
                timestamp=time.time(),
                loss=loss.item(),
                accuracy=accuracy,
                perplexity=np.exp(loss.item()),
                learning_rate=config['learning_rate'],
                gradient_norm=grad_norm,
                iterations_per_sec=iters_per_sec,
                hebbian_encoder_norm=hebbian_encoder_norm,
                hebbian_decoder_norm=hebbian_decoder_norm,
                hebbian_encoder_v_norm=hebbian_encoder_v_norm,
                **gpu_metrics  # Unpack GPU metrics
            )

            with open(metrics_file, 'a') as f:
                f.write(metrics.model_dump_json() + '\n')

        # ====================================================================
        # Infrastructure: Checkpoint Saving (CUSTOMIZE save_dict if needed)
        # ====================================================================
        if iteration % config['checkpoint_interval'] == 0 and iteration > 0:
            checkpoint_path = CHECKPOINT_DIR / f"iter{iteration}.pt"
            torch.save({
                'iteration': iteration,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss.item(),
                'config': CONFIG,
            }, checkpoint_path)
            print(f"  ✓ Checkpoint saved: {checkpoint_path.name}")

        # ====================================================================
        # Infrastructure: Convergence Check (DO NOT MODIFY)
        # ====================================================================
        converged, info = convergence.check_convergence()
        if converged:
            print(f"\n{'='*80}")
            print("CONVERGENCE DETECTED")
            print(f"{'='*80}")
            print(f"Final iteration: {iteration}")
            print(f"Final loss: {loss.item():.4f}")
            print(f"Improvement over window: {info['improvement']:.4f}")
            print(f"Threshold: {info['threshold']:.4f}")
            print(f"{'='*80}\n")

            # Save final checkpoint
            checkpoint_path = CHECKPOINT_DIR / f"final_iter{iteration}.pt"
            torch.save({
                'iteration': iteration,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss.item(),
                'config': CONFIG,
                'convergence_info': info,
            }, checkpoint_path)
            print(f"✓ Final checkpoint saved: {checkpoint_path.name}")

            break

    return iteration


# ============================================================================
# Main Execution
# ============================================================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--clean-start', action='store_true',
                       help='Start fresh (remove existing runs and checkpoints)')
    args = parser.parse_args()

    # Handle clean start
    if args.clean_start:
        import shutil
        runs_dir = Path(__file__).parent.parent / "runs"
        checkpoints_dir = Path(__file__).parent.parent / "checkpoints"

        if runs_dir.exists():
            shutil.rmtree(runs_dir)
            print(f"✓ Removed: {runs_dir}")

        if checkpoints_dir.exists():
            shutil.rmtree(checkpoints_dir)
            print(f"✓ Removed: {checkpoints_dir}")

        # Recreate directories
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        print("✓ Clean start: All previous runs and checkpoints removed\n")

    print("="*80)
    print(f"EXPERIMENT: {CONFIG['experiment']}")
    print(f"Version: {CONFIG['version']}")
    print(f"Run timestamp: {RUN_TIMESTAMP}")
    print(f"Output directory: {OUTPUT_DIR}")
    print("="*80)

    # Save config
    config_file = OUTPUT_DIR / "config.json"
    with open(config_file, 'w') as f:
        json.dump(CONFIG, f, indent=2)
    print(f"\n✓ Config saved: {config_file}\n")

    # Set device
    device = torch.device(CONFIG['device'])
    print(f"Device: {device}\n")

    # Load dataset
    print("Loading dataset...")
    dataset = load_dataset(CONFIG['dataset_path'])
    print(f"✓ Dataset: {len(dataset):,} bytes\n")

    # Initialize model
    print("Initializing model...")
    model_config = BDHConfig(**CONFIG['model'])
    model = BDH(model_config).to(device)
    print(f"✓ Model initialized")
    print(f"  Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"  Device: {next(model.parameters()).device}\n")

    # Initialize optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])

    # Train
    final_iteration = train(model, optimizer, dataset, CONFIG, device)

    print("\n" + "="*80)
    print("TRAINING COMPLETE")
    print("="*80)
    print(f"Final iteration: {final_iteration}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Checkpoints: {CHECKPOINT_DIR}")
    print("="*80)


if __name__ == "__main__":
    main()
