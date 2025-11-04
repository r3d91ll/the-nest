#!/usr/bin/env python3
"""
Phase 1 Revised: Unified Curriculum to Convergence

Trains BDH model on unified 6-level curriculum with uniform sampling.
Stops at convergence (NOT grokking) to provide baseline for Phase 2 comparison.

Key differences from original Phase 1:
- Unified curriculum (all 6 levels simultaneously)
- Uniform sampling weights (no shifting)
- Convergence-based stopping (not per-level)
- GPU: cuda:0 (Phase 2 uses cuda:1)

Research Question:
Can unified curriculum training to convergence (without extended grokking)
achieve non-zero performance on benchmarks?

Created: 2025-11-02
"""

import sys
import os
import json
import time
import subprocess
import argparse
import gc
from pathlib import Path
from typing import Any
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import numpy as np

# Add BDH root to path
BDH_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(BDH_ROOT))

import torch
import torch.nn as nn

from bdh import BDHConfig
from src.models.bdh_instrumented import InstrumentedBDH

# Import unified multimodal dataloader (NO curriculum levels)
from unified_multimodal_dataloader import UnifiedMultimodalDataLoader

# Import centralized utilities
from src.utils import (
    add_clean_start_argument,
    handle_clean_start,
    generate_experiment_readme,
)

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def convert_to_python_types(obj: Any) -> Any:
    """
    Recursively convert numpy types to Python native types for JSON serialization.
    """
    if isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, (np.integer, np.int64, np.int32, np.int16, np.int8)):
        return int(obj)
    elif isinstance(obj, (np.floating, np.float64, np.float32, np.float16)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {k: convert_to_python_types(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_python_types(item) for item in obj]
    else:
        return obj

# ============================================================================
# CONFIGURATION
# ============================================================================

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATASETS_ROOT = Path(__file__).parent.parent.parent.parent / "training-datasets"

# Parse command-line arguments FIRST
parser = add_clean_start_argument(argparse.ArgumentParser(
    description='Phase 1 Revised: Unified Curriculum to Convergence'
))
parser.add_argument('--resume', type=str, default=None,
                    help='Resume from checkpoint (path to .pt file)')
parser.add_argument('--run-name', type=str, default=None,
                    help='Run directory name (if not specified, generates timestamp)')
args = parser.parse_args()

# Determine output directory
if args.resume:
    checkpoint_path = Path(args.resume)
    OUTPUT_DIR = checkpoint_path.parent.parent
    print(f"📂 Resuming into existing directory: {OUTPUT_DIR}")
elif args.run_name:
    OUTPUT_DIR = PROJECT_ROOT / "runs" / args.run_name
    print(f"📂 Using specified run name: {args.run_name}")
else:
    OUTPUT_DIR = PROJECT_ROOT / "runs" / f"convergence_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

# Create directory if not resuming
if not args.resume:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    handle_clean_start(OUTPUT_DIR, args.clean_start)

METRICS_FILE = OUTPUT_DIR / "metrics.jsonl"
CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"
CHECKPOINTS_DIR.mkdir(exist_ok=True)

# Training configuration
BATCH_SIZE = 1  # Absolute minimum - 403M params maxes out GPU
BLOCK_SIZE = 256
LEARNING_RATE = 1e-3
MAX_ITERS = 50000  # Safety limit (will stop earlier at convergence)
DEVICE = 'cuda:0'  # GPU 0 (Phase 2 uses cuda:1)

# Convergence detection thresholds
PLATEAU_THRESHOLD = 0.01     # 1% change
PLATEAU_WINDOW = 500         # iterations
ASYMPTOTE_RATIO = 0.95       # 95% of estimated asymptote
MIN_ITERS_BEFORE_CONVERGENCE = 5000  # Don't check convergence before this

# Logging intervals
LOG_INTERVAL = 10           # Console logging every N iters
EVAL_INTERVAL = 10          # Validation every N iters (frequent convergence checks)
CHECKPOINT_INTERVAL = 500   # Save checkpoint every N iters

# ============================================================================
# METRICS LOGGING
# ============================================================================

class MetricsLogger:
    """Log training metrics to JSONL file for dashboard"""

    def __init__(self, metrics_file: Path, gpu_id: int = 0):
        self.metrics_file = metrics_file
        self.gpu_id = gpu_id
        self.history = []  # Keep bounded history for convergence detection

    def log(self, iteration: int, train_loss: float, val_loss: Optional[float] = None,
            converged: bool = False, convergence_reason: Optional[str] = None):
        """Log metrics to file"""

        metrics = {
            'iteration': iteration,
            'train_loss': train_loss,
            'timestamp': time.time(),
        }

        if val_loss is not None:
            metrics['val_loss'] = val_loss
            metrics['gap'] = val_loss - train_loss

        # Convergence detection
        if converged:
            metrics['converged'] = True
            if convergence_reason:
                metrics['convergence_reason'] = convergence_reason

        # GPU metrics
        if torch.cuda.is_available():
            metrics['gpu_mem_mb'] = torch.cuda.max_memory_allocated(self.gpu_id) / 1024 / 1024

        # Add to history (keep last 2000 for convergence detection)
        self.history.append(metrics)
        if len(self.history) > 2000:
            self.history = self.history[-2000:]

        # Convert numpy types to Python native for JSON
        metrics = convert_to_python_types(metrics)

        # Append to JSONL file
        with open(self.metrics_file, 'a') as f:
            f.write(json.dumps(metrics) + '\n')

    def get_val_losses(self) -> List[float]:
        """Get all validation losses from history"""
        return [m['val_loss'] for m in self.history if 'val_loss' in m]


# ============================================================================
# CONVERGENCE DETECTION
# ============================================================================

class ConvergenceDetector:
    """Detect when training has converged"""

    def __init__(self, plateau_threshold: float, plateau_window: int,
                 asymptote_ratio: float, min_iters: int):
        self.plateau_threshold = plateau_threshold
        self.plateau_window = plateau_window
        self.asymptote_ratio = asymptote_ratio
        self.min_iters = min_iters

    def check_convergence(self, metrics_logger: MetricsLogger, iteration: int) -> Tuple[bool, Optional[str]]:
        """
        Check if training has converged.

        Returns:
            (converged: bool, reason: str)
        """
        # Don't check before minimum iterations
        if iteration < self.min_iters:
            return False, None

        val_losses = metrics_logger.get_val_losses()

        if len(val_losses) < self.plateau_window:
            return False, None

        # Check 1: Loss plateau (< 1% change over window)
        if self._check_plateau(val_losses):
            return True, f"Plateau detected: <{self.plateau_threshold*100:.0f}% change over {self.plateau_window} iters"

        # Check 2: Asymptotic approach (95% of estimated asymptote)
        if self._check_asymptote(val_losses):
            asymptote = self._estimate_asymptote(val_losses)
            return True, f"Asymptote reached: {val_losses[-1]:.4f} <= {asymptote:.4f} ({self.asymptote_ratio*100:.0f}%)"

        return False, None

    def _check_plateau(self, val_losses: List[float]) -> bool:
        """Check if validation loss has plateaued"""
        if len(val_losses) < self.plateau_window:
            return False

        recent = val_losses[-self.plateau_window:]
        oldest = recent[0]
        newest = recent[-1]

        # Calculate percent change
        change = abs(newest - oldest) / (oldest + 1e-8)

        # Plateau if change < threshold AND not increasing significantly
        return change < self.plateau_threshold and newest <= oldest * 1.01

    def _check_asymptote(self, val_losses: List[float]) -> bool:
        """Check if approaching estimated asymptote"""
        if len(val_losses) < 1000:
            return False

        asymptote = self._estimate_asymptote(val_losses)
        current = val_losses[-1]

        # Check if current loss is within asymptote_ratio of estimated asymptote
        return current <= asymptote * (1.0 / self.asymptote_ratio)

    def _estimate_asymptote(self, val_losses: List[float], lookback: int = 1000) -> float:
        """
        Estimate asymptotic loss using bottom 5th percentile of recent history.
        """
        recent = val_losses[-lookback:] if len(val_losses) >= lookback else val_losses
        # Assume asymptote is near the best recent performance
        return np.percentile(recent, 5)


# ============================================================================
# MODEL EVALUATION
# ============================================================================

def evaluate_model(model: InstrumentedBDH, dataloader: UnifiedMultimodalDataLoader,
                  split: str, max_samples: int = 100) -> float:
    """Evaluate model on validation set"""

    model.eval()
    total_loss = 0.0
    n_samples = 0

    with torch.no_grad():
        for _ in range(max_samples):
            x, y, _ = dataloader.get_batch()
            logits, loss = model(x, y)
            total_loss += loss.item()
            n_samples += 1

    model.train()
    return total_loss / n_samples


# ============================================================================
# TRAINING LOOP
# ============================================================================

def train():
    """Main training loop with convergence detection"""

    print(f"\n{'='*80}")
    print("INITIALIZING TRAINING")
    print(f"{'='*80}\n")

    # Initialize train dataloader
    print("Loading training data...")
    train_loader = UnifiedMultimodalDataLoader(
        datasets_root=DATASETS_ROOT,
        batch_size=BATCH_SIZE,
        block_size=BLOCK_SIZE,
        device=DEVICE,
        split='train',
        vocab_size=256
    )

    # Initialize validation dataloader
    print("\nLoading validation data...")
    val_loader = UnifiedMultimodalDataLoader(
        datasets_root=DATASETS_ROOT,
        batch_size=BATCH_SIZE,
        block_size=BLOCK_SIZE,
        device=DEVICE,
        split='val',
        vocab_size=256
    )

    # Initialize metrics logger
    gpu_id = int(DEVICE.split(':')[1]) if ':' in DEVICE and DEVICE.startswith('cuda') else 0
    metrics_logger = MetricsLogger(METRICS_FILE, gpu_id)

    # Initialize convergence detector
    convergence_detector = ConvergenceDetector(
        plateau_threshold=PLATEAU_THRESHOLD,
        plateau_window=PLATEAU_WINDOW,
        asymptote_ratio=ASYMPTOTE_RATIO,
        min_iters=MIN_ITERS_BEFORE_CONVERGENCE
    )

    # Initialize model
    print("\n🧠 Initializing BDH model (403M parameters)...")
    config = BDHConfig(
        vocab_size=256,
        n_embd=1024,
        n_layer=16,
        n_head=16,
    )

    model = InstrumentedBDH(config)
    model = model.to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")

    # Save config
    config_dict = {
        'experiment': 'phase1_unified_convergence',
        'hypothesis': 'Unified curriculum training to convergence (without grokking) achieves non-zero benchmark performance',
        'research_question': 'Does unified curriculum alone (stopping at convergence) provide reasonable baseline?',
        'training_approach': 'Unified 6-level dataset, uniform sampling, stop at convergence',
        'batch_size': BATCH_SIZE,
        'block_size': BLOCK_SIZE,
        'learning_rate': LEARNING_RATE,
        'max_iters': MAX_ITERS,
        'device': DEVICE,
        'model': {
            'n_embd': config.n_embd,
            'n_layer': config.n_layer,
            'n_head': config.n_head,
            'vocab_size': config.vocab_size,
            'n_params': n_params,
        },
        'convergence_thresholds': {
            'plateau_threshold': PLATEAU_THRESHOLD,
            'plateau_window': PLATEAU_WINDOW,
            'asymptote_ratio': ASYMPTOTE_RATIO,
            'min_iters': MIN_ITERS_BEFORE_CONVERGENCE,
        },
        'datasets': train_loader.get_modality_info(),
    }
    with open(OUTPUT_DIR / "config.json", 'w') as f:
        json.dump(config_dict, f, indent=2)

    # Generate experiment README
    print("\n📝 Generating experiment README...")
    generate_experiment_readme(
        output_dir=OUTPUT_DIR,
        config=config_dict,
        experiment_name="Phase 1 Revised: Unified Curriculum to Convergence",
        hypothesis="Unified curriculum training to convergence (without extended grokking) provides reasonable baseline performance",
        architecture_notes=f"""
### Model Architecture
- **Parameters**: {n_params:,} (403M)
- **Layers**: 16
- **Embedding Dimension**: 1024
- **Attention Heads**: 16

### Training Approach
- **Unified Multimodal Dataset**: Text + Audio + Image (239K samples)
- **Sampling**: Uniform probability across all 10 data sources
- **Key Principle**: NO curriculum levels - consistent data distribution (no moving target)
- **Stop Condition**: Convergence (NOT grokking)

### Convergence Detection
Training stops when ANY of these criteria met:
1. **Loss Plateau**: Val loss change < {PLATEAU_THRESHOLD*100:.0f}% over {PLATEAU_WINDOW} iterations
2. **Asymptotic Approach**: Val loss ≤ {ASYMPTOTE_RATIO*100:.0f}% of estimated asymptote
3. **Safety Limit**: {MAX_ITERS:,} iterations

### Expected Duration
1-2 days to convergence (much faster than Phase 2 grokking: 7-10 days)
"""
    )
    print(f"  ✓ README generated: {OUTPUT_DIR / 'README.md'}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # Handle checkpoint resumption
    start_iter = 0
    if args.resume:
        print(f"\n📂 Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=DEVICE)

        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_iter = checkpoint['iteration'] + 1

        print(f"  ✓ Loaded model and optimizer state")
        print(f"  ✓ Resuming from iteration {start_iter}")
        print(f"  ✓ Previous loss: {checkpoint.get('loss', 'N/A')}")

    print(f"\n{'='*80}")
    print("TRAINING START" if start_iter == 0 else f"TRAINING RESUME (from iter {start_iter})")
    print(f"{'='*80}\n")

    dataset_info = train_loader.get_modality_info()
    print(f"Unified Multimodal Dataset: {dataset_info['total_samples']:,} samples")
    print(f"  {dataset_info['sources']} data sources with uniform sampling")
    for modality, count in dataset_info['modality_distribution'].items():
        print(f"  - {modality}: {count:,} samples")
    print(f"Training with consistent data distribution (NO curriculum levels)")
    print(f"Will stop automatically when convergence detected")
    print()

    start_time = time.time()

    # Create metrics file immediately with initial entry (only if starting fresh)
    if start_iter == 0:
        metrics_logger.log(iteration=0, train_loss=0.0)

    for iter_num in range(start_iter, MAX_ITERS):

        # Training step
        x, y, modality = train_loader.get_batch()
        logits, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        train_loss = loss.item()

        # Periodic memory cleanup
        if iter_num % 100 == 0:
            if DEVICE.startswith('cuda'):
                torch.cuda.empty_cache()
            gc.collect()
            # Clear linecache
            import linecache
            linecache.clearcache()

        # Console logging
        if iter_num % LOG_INTERVAL == 0:
            elapsed = time.time() - start_time
            print(f"  Iter {iter_num:6d} | {modality:5s} | Loss: {train_loss:.4f} | "
                  f"Elapsed: {elapsed/3600:.1f}h", end='\r')

        # Metrics logging (every 10 iterations)
        if iter_num % LOG_INTERVAL == 0:
            metrics_logger.log(iteration=iter_num, train_loss=train_loss)

        # Validation and convergence check
        if iter_num % EVAL_INTERVAL == 0 and iter_num > 0:
            val_loss = evaluate_model(model, val_loader, 'val', max_samples=100)

            # Check convergence
            converged, reason = convergence_detector.check_convergence(metrics_logger, iter_num)

            # Log metrics
            metrics_logger.log(
                iteration=iter_num,
                train_loss=train_loss,
                val_loss=val_loss,
                converged=converged,
                convergence_reason=reason
            )

            print()  # New line after progress
            print(f"  📊 Iter {iter_num:6d} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
                  f"Gap: {val_loss - train_loss:+.4f}")

            if converged:
                print(f"\n  🎯 CONVERGENCE DETECTED: {reason}")
                print(f"  Stopping training at iteration {iter_num}")

                # Save final checkpoint
                final_checkpoint_path = CHECKPOINTS_DIR / "checkpoint_final.pt"
                torch.save({
                    'iteration': iter_num,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': train_loss,
                    'val_loss': val_loss,
                    'config': config_dict,
                    'convergence_reason': reason,
                }, final_checkpoint_path)
                print(f"  💾 Final checkpoint saved: {final_checkpoint_path.name}")

                break

        # Periodic checkpointing
        if iter_num % CHECKPOINT_INTERVAL == 0 and iter_num > 0:
            checkpoint_path = CHECKPOINTS_DIR / f"checkpoint_iter_{iter_num}.pt"
            torch.save({
                'iteration': iter_num,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': train_loss,
                'config': config_dict,
            }, checkpoint_path)
            print()  # New line
            print(f"  💾 Checkpoint saved: {checkpoint_path.name}")

    # Training complete
    elapsed_total = time.time() - start_time
    print(f"\n{'='*80}")
    print("TRAINING COMPLETE")
    print(f"{'='*80}")
    print(f"Total time: {elapsed_total/3600:.1f} hours")
    print(f"Final iteration: {iter_num}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    train()
