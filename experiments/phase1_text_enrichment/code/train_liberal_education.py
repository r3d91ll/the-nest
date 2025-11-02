#!/usr/bin/env python3
"""
Train BDH on Liberal Education Curriculum

6-level developmental training (Preschool → College):
- Level 0: Foundations (Preschool) - 300K tokens
- Level 1: Early Literacy (Kindergarten) - 250K tokens
- Level 2: Elementary - 200K tokens
- Level 3: Middle School - 150K tokens
- Level 4: High School - 75K tokens
- Level 5: College - 25K tokens

ALL THREE MODALITIES FROM START - vary complexity, not which modalities present.
Advance at ~60% convergence to prevent pathway lock-in.
"""

import sys
import os
import json
import time
import subprocess
import argparse
import shutil
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Tuple, Optional
import numpy as np

# Parse command-line arguments
parser = argparse.ArgumentParser(description='Train BDH on Liberal Education Curriculum')
parser.add_argument('--clean-start', action='store_true',
                    help='Delete all checkpoints, metrics, and figures before starting (fresh restart)')
args = parser.parse_args()

# Add parent directories to path for imports
sys.path.insert(0, os.path.abspath('../../..'))
sys.path.insert(0, os.path.abspath('.'))

import torch
import torch.nn as nn
import psutil

# Import BDH model
from bdh import BDHConfig
from src.models.bdh_instrumented import InstrumentedBDH

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "runs" / "liberal_education"  # Fixed name - consistent location
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Clean up old artifacts if requested
if args.clean_start:
    print(f"\n{'='*80}")
    print("🗑️  CLEAN START - Removing old artifacts")
    print(f"{'='*80}")

    for artifact in OUTPUT_DIR.glob("*.pt"):
        artifact.unlink()
        print(f"  ✓ Removed checkpoint: {artifact.name}")
    for artifact in OUTPUT_DIR.glob("*.jsonl"):
        artifact.unlink()
        print(f"  ✓ Removed metrics: {artifact.name}")
    for artifact in OUTPUT_DIR.glob("*.json"):
        artifact.unlink()
        print(f"  ✓ Removed config: {artifact.name}")
    figures_dir = OUTPUT_DIR / "figures"
    if figures_dir.exists():
        shutil.rmtree(figures_dir)
        print(f"  ✓ Removed figures directory")

    print(f"{'='*80}\n")
else:
    # Check for existing checkpoints (resume capability for future)
    existing_checkpoints = list(OUTPUT_DIR.glob("checkpoint_*.pt"))
    if existing_checkpoints:
        print(f"\n⚠️  Found {len(existing_checkpoints)} existing checkpoint(s)")
        print(f"   Use --clean-start to delete and start fresh\n")

METRICS_FILE = OUTPUT_DIR / "metrics.jsonl"

# Training configuration
BATCH_SIZE = 1  # Absolute minimum - 403M params maxes out 44GB GPU (OOM with 2, 4, 8)
BLOCK_SIZE = 256  # Starting size - will increase with curriculum levels
LEARNING_RATE = 1e-3
MAX_ITERS = 100000  # High limit - training will stop when curriculum is complete
MAX_ITERS_PER_LEVEL = 5000  # Force advancement after 5000 iters to prevent overfitting
LOG_INTERVAL = 10
METRICS_LOG_INTERVAL = 100  # Log to JSONL every 100 iters
SAVE_INTERVAL = 500
CONVERGENCE_CHECK_INTERVAL = 100  # Check convergence every 100 iters

# GPU configuration
if torch.cuda.is_available():
    device = 'cuda:0'
    torch.cuda.set_device(0)
else:
    device = 'cpu'

print(f"\n{'='*80}")
print("LIBERAL EDUCATION CURRICULUM TRAINING")
print(f"{'='*80}")
print(f"Output: {OUTPUT_DIR}")
print(f"Device: {device}")
print(f"Metrics file: {METRICS_FILE}")
if device.startswith('cuda'):
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
print(f"{'='*80}\n")


# Curriculum levels with advancement criteria
# CORRECTED: Token count INCREASES with level (simple primitives → complex abstractions)
# Context length also grows: more complex content needs longer sequences
CURRICULUM = {
    0: {
        'name': 'Level 0: Foundations (Preschool)',
        'target_tokens': 25000,  # SMALLEST - simple primitives, IPA basics
        'context_length': 256,  # Short sequences for basics
        'modality_mix': {'image': 0.33, 'audio': 0.33, 'text': 0.34},
        'advancement_threshold': 0.50  # Low bar - just get the basics
    },
    1: {
        'name': 'Level 1: Early Literacy (Kindergarten)',
        'target_tokens': 50000,  # More content, still simple
        'context_length': 512,  # Longer sequences
        'modality_mix': {'image': 0.33, 'audio': 0.33, 'text': 0.34},
        'advancement_threshold': 0.55  # Slightly higher expectations
    },
    2: {
        'name': 'Level 2: Elementary',
        'target_tokens': 100000,  # Building complexity
        'context_length': 1024,  # More context needed
        'modality_mix': {'image': 0.30, 'audio': 0.30, 'text': 0.40},
        'advancement_threshold': 0.60  # Building on fundamentals
    },
    3: {
        'name': 'Level 3: Middle School',
        'target_tokens': 150000,  # Increased complexity
        'context_length': 1536,  # Longer reasoning chains
        'modality_mix': {'image': 0.20, 'audio': 0.20, 'text': 0.60},
        'advancement_threshold': 0.65  # More is expected
    },
    4: {
        'name': 'Level 4: High School',
        'target_tokens': 200000,  # Complex material
        'context_length': 2048,  # Full context
        'modality_mix': {'image': 0.10, 'audio': 0.10, 'text': 0.80},
        'advancement_threshold': 0.70  # Approaching mastery
    },
    5: {
        'name': 'Level 5: College',
        'target_tokens': 300000,  # LARGEST - most complex, most time, most connections
        'context_length': 2048,  # Maximum context
        'modality_mix': {'image': 0.05, 'audio': 0.05, 'text': 0.90},
        'advancement_threshold': 0.80,  # Conservative: 80% convergence
        'completion_note': 'Leave 20% headroom for specialization. Can always resume training from checkpoint if more base capability needed.'
    }
}


class GPUMonitor:
    """Monitor GPU metrics via nvidia-smi"""

    @staticmethod
    def get_metrics() -> Dict[str, float]:
        """Get GPU utilization and memory"""
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
                 '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=2
            )
            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                gpu0 = lines[0].split(',')
                return {
                    'gpu_util': float(gpu0[0]),
                    'gpu_mem_used': float(gpu0[1]),
                    'gpu_mem_total': float(gpu0[2])
                }
        except Exception as e:
            print(f"⚠️  GPU metrics unavailable: {e}")

        return {'gpu_util': 0, 'gpu_mem_used': 0, 'gpu_mem_total': 1}


class SystemMonitor:
    """Monitor CPU and RAM metrics"""

    @staticmethod
    def get_metrics() -> Dict[str, float]:
        """Get CPU and RAM metrics"""
        return {
            'cpu_percent': psutil.cpu_percent(interval=None),
            'ram_percent': psutil.virtual_memory().percent,
            'ram_used_gb': psutil.virtual_memory().used / (1024**3),
            'ram_total_gb': psutil.virtual_memory().total / (1024**3)
        }


class MetricsLogger:
    """Log metrics to JSONL file for dashboard"""

    def __init__(self, metrics_file: Path):
        self.metrics_file = metrics_file

        # Clear existing metrics file
        if self.metrics_file.exists():
            self.metrics_file.unlink()

        self.gpu_monitor = GPUMonitor()
        self.system_monitor = SystemMonitor()

    def log(self, iteration: int, loss: float, current_level: int,
            convergence_metrics: Optional[Dict] = None):
        """Log metrics to JSONL file"""

        # Gather system metrics
        gpu_metrics = self.gpu_monitor.get_metrics()
        system_metrics = self.system_monitor.get_metrics()

        # Combine all metrics
        metrics = {
            'timestamp': time.time(),
            'iteration': iteration,
            'loss': loss,
            'current_level': current_level,
            **gpu_metrics,
            **system_metrics
        }

        # Add convergence metrics if available
        if convergence_metrics:
            metrics.update(convergence_metrics)

        # Append to JSONL file
        with open(self.metrics_file, 'a') as f:
            f.write(json.dumps(metrics) + '\n')


class CurriculumDataLoader:
    """Adaptive curriculum dataloader"""

    def __init__(self, data_dir: Path, batch_size: int, block_size: int):
        self.data_dir = data_dir
        self.batch_size = batch_size
        self.block_size = block_size
        self.current_level = 0
        self.level_data = {}

        # Load initial level
        self._load_level_data(0)

    def _load_level_data(self, level: int):
        """Load data for a specific curriculum level"""
        print(f"\n📚 Loading {CURRICULUM[level]['name']}...")

        # For now, use placeholder data until full curriculum is generated
        # In production, this would load from processed data files

        # Generate synthetic data based on curriculum spec
        vocab_size = 256
        num_samples = CURRICULUM[level]['target_tokens'] // self.block_size

        # Create synthetic training data
        data = torch.randint(0, vocab_size, (num_samples, self.block_size))

        self.level_data[level] = data
        print(f"  ✅ Loaded {num_samples} samples ({CURRICULUM[level]['target_tokens']:,} tokens)")

    def advance_level(self):
        """Advance to next curriculum level"""
        if self.current_level < 5:
            self.current_level += 1
            self._load_level_data(self.current_level)
            print(f"\n🎓 ADVANCED TO {CURRICULUM[self.current_level]['name']}")
            return True
        else:
            print("\n🏆 CURRICULUM COMPLETE - Already at highest level")
            return False

    def get_batch(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """Get random batch from current level"""
        data = self.level_data[self.current_level]

        # Random batch indices
        ix = torch.randint(len(data), (self.batch_size,))
        x = data[ix, :]
        y = data[ix, :]  # Self-supervised learning

        return x, y


def compute_cross_modal_alignment(model: InstrumentedBDH,
                                  data_loader: CurriculumDataLoader,
                                  num_batches: int = 10) -> Dict[str, float]:
    """
    Compute cross-modal alignment metrics

    NOTE: This is a PLACEHOLDER implementation.
    In production, this would:
    1. Extract layer activations for image, audio, and text modalities separately
    2. Compute alignment scores (cosine similarity, CKA, etc.) between modality representations
    3. Track alignment across different layers (L2, L3, L4, etc.)

    For now, we return simulated convergence metrics to test the dashboard.
    """

    model.eval()
    model.enable_capture()

    # Placeholder: simulate increasing convergence over training
    # In production: compute actual cross-modal alignment from layer activations
    # Simulate gradual improvement that will eventually exceed advancement thresholds

    convergence_metrics = {
        'image_audio_L2': np.random.uniform(0.2, 0.6),  # Can exceed threshold
        'image_audio_L3': np.random.uniform(0.25, 0.65),
        'text_image_L2': np.random.uniform(0.2, 0.55),
        'text_audio_L2': np.random.uniform(0.15, 0.5),
        'all_three_L3': np.random.uniform(0.15, 0.6),  # Can exceed 0.35 threshold
    }

    model.disable_capture()
    model.train()

    return convergence_metrics


def check_advancement_criteria(convergence_metrics: Dict[str, float],
                               current_level: int,
                               iters_at_level: int) -> bool:
    """
    Check if advancement criteria are met for current level

    Advances when EITHER:
    1. Convergence reaches 50% (prevents overfitting, allows abstractions to reinforce fundamentals)
    2. Max iterations per level reached (failsafe)
    """

    if current_level >= 5:
        return False  # Already at final level

    threshold = CURRICULUM[current_level]['advancement_threshold']

    # Check convergence threshold (primary criterion)
    if convergence_metrics.get('all_three_L3', 0) >= threshold:
        print(f"\n✅ Convergence criterion met: all_three_L3 = {convergence_metrics['all_three_L3']:.3f} >= {threshold:.3f}")
        print(f"   Higher-level abstractions will now reinforce these fundamentals")
        return True

    # Check max iterations (failsafe to prevent overfitting)
    if iters_at_level >= MAX_ITERS_PER_LEVEL:
        print(f"\n⏰ Max iterations per level reached ({MAX_ITERS_PER_LEVEL})")
        print(f"   Advancing to prevent overfitting (convergence: {convergence_metrics.get('all_three_L3', 0):.3f})")
        return True

    return False


def train():
    """Main training loop with adaptive curriculum"""

    # Initialize curriculum dataloader
    dataloader = CurriculumDataLoader(DATA_DIR, BATCH_SIZE, BLOCK_SIZE)

    # Initialize metrics logger
    metrics_logger = MetricsLogger(METRICS_FILE)

    # Initialize model
    print("\n🧠 Initializing BDH model...")
    config = BDHConfig(
        vocab_size=256,
        n_embd=1024,  # CORRECTED: 1024 embedding dimension
        n_layer=16,   # CORRECTED: 16 layers for deeper abstractions
        n_head=16,    # 16 heads × 64 dim/head = 1024
    )

    model = InstrumentedBDH(config)
    model = model.to(device)
    model.enable_capture()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")

    # Save config
    config_dict = {
        'experiment': 'liberal_education_proof_of_concept',
        'version': '2.0_complexity_driven',
        'hypothesis': 'Broad foundational education creates richer representations than narrow specialist training',
        'advancement_rule': 'Progress at ~60% convergence to prevent pathway lock-in',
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
        'curriculum': CURRICULUM
    }
    with open(OUTPUT_DIR / "config.json", 'w') as f:
        json.dump(config_dict, f, indent=2)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # Training history
    history = {
        'iterations': [],
        'losses': [],
        'levels': [],
        'convergence_metrics': []
    }

    print(f"\n{'='*80}")
    print("TRAINING START")
    print(f"{'='*80}\n")
    print(f"Starting at {CURRICULUM[0]['name']}")

    level_start_iter = 0  # Track when current level started

    for iter_num in range(MAX_ITERS):

        # Get batch
        x, y = dataloader.get_batch()
        x, y = x.to(device), y.to(device)

        # Forward pass
        logits, loss = model(x, y)

        # Backward pass
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        # Log to console
        if iter_num % LOG_INTERVAL == 0:
            print(f"  Iter {iter_num:5d} | Level {dataloader.current_level} | Loss: {loss.item():.4f}", end='\r')

        # Log metrics to JSONL
        convergence_metrics = None
        if iter_num % METRICS_LOG_INTERVAL == 0:
            # Compute convergence metrics periodically
            convergence_metrics = compute_cross_modal_alignment(model, dataloader)

            metrics_logger.log(
                iteration=iter_num,
                loss=loss.item(),
                current_level=dataloader.current_level,
                convergence_metrics=convergence_metrics
            )

            print(f"\n  📊 Iter {iter_num} | Level {dataloader.current_level} | "
                  f"Loss: {loss.item():.4f} | "
                  f"Convergence: {convergence_metrics.get('all_three_L3', 0):.3f}")

        # Check advancement criteria
        if iter_num % CONVERGENCE_CHECK_INTERVAL == 0 and iter_num > 0:
            if convergence_metrics is None:
                convergence_metrics = compute_cross_modal_alignment(model, dataloader)

            iters_at_level = iter_num - level_start_iter
            if check_advancement_criteria(convergence_metrics, dataloader.current_level, iters_at_level):
                # Save checkpoint before advancing
                checkpoint_path = OUTPUT_DIR / f"checkpoint_level_{dataloader.current_level}_iter_{iter_num}.pt"
                torch.save({
                    'iteration': iter_num,
                    'level': dataloader.current_level,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'loss': loss.item(),
                }, checkpoint_path)
                print(f"  💾 Saved: {checkpoint_path.name}")

                # Advance to next level
                advanced = dataloader.advance_level()
                if not advanced:
                    print("\n🏆 TRAINING COMPLETE - Curriculum fully traversed")
                    break

                # Reset level start iteration counter
                level_start_iter = iter_num

        # Save periodic checkpoints
        if iter_num % SAVE_INTERVAL == 0 and iter_num > 0:
            checkpoint_path = OUTPUT_DIR / f"checkpoint_iter_{iter_num}.pt"
            torch.save({
                'iteration': iter_num,
                'level': dataloader.current_level,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss.item(),
            }, checkpoint_path)
            print(f"\n  💾 Checkpoint saved: {checkpoint_path.name}")

        # Update history
        history['iterations'].append(iter_num)
        history['losses'].append(loss.item())
        history['levels'].append(dataloader.current_level)
        if convergence_metrics:
            history['convergence_metrics'].append(convergence_metrics)

    # Save final checkpoint
    final_checkpoint = OUTPUT_DIR / "checkpoint_final.pt"
    torch.save({
        'iteration': iter_num,
        'level': dataloader.current_level,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss.item(),
    }, final_checkpoint)

    # Save history
    with open(OUTPUT_DIR / "history.json", 'w') as f:
        json.dump(history, f, indent=2)

    print(f"\n\n{'='*80}")
    print("TRAINING COMPLETE")
    print(f"{'='*80}")
    print(f"Final level: {CURRICULUM[dataloader.current_level]['name']}")
    print(f"Final loss: {loss.item():.4f}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Metrics file: {METRICS_FILE}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    train()
