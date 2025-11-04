#!/usr/bin/env python3
"""
Phase 2: Grokking Study Training Script

Trains BDH model on unified 6-level curriculum with uniform sampling.
Tests whether extended training (7-10 days) induces grokking through
consistent data distribution.

Key differences from Phase 1:
- All 6 levels loaded simultaneously (not sequential)
- Uniform curriculum weights throughout training (no shifting)
- Grokking detection with auto-stopping (≥3/5 criteria)
- Convergence measured on ENTIRE unified dataset
- GPU: cuda:1 (Phase 1 uses cuda:0)

Research Question:
Does continued training with uniform curriculum sampling induce grokking -
a phase transition from memorization to true cross-modal reasoning?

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

# Add parent directories to path for imports
sys.path.insert(0, os.path.abspath('../../..'))
sys.path.insert(0, os.path.abspath('.'))

import torch
import torch.nn as nn
import psutil

# Import BDH model
from bdh import BDHConfig
from src.models.bdh_instrumented import InstrumentedBDH

# Import unified multimodal dataloader (NO curriculum levels)
from unified_multimodal_dataloader import UnifiedMultimodalDataLoader

# Import grokking detection functions
from src.utils.dashboard.components.grokking_metrics import (
    detect_gap_collapse,
    detect_plateau_drop,
    detect_sustained_improvement,
    detect_cross_modal_transfer,
    detect_statistical_stability,
    GrokkingThresholds
)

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

    Handles:
    - numpy.bool_ -> bool
    - numpy.int* -> int
    - numpy.float* -> float
    - numpy.ndarray -> list
    - dict -> recursively converted dict
    - list -> recursively converted list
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
    description='Phase 2: Grokking Study - Train BDH with unified curriculum'
))
parser.add_argument('--resume', type=str, default=None,
                    help='Resume from checkpoint (path to .pt file)')
parser.add_argument('--run-name', type=str, default=None,
                    help='Run directory name (if not specified, generates timestamp)')
args = parser.parse_args()

# Determine output directory
if args.resume:
    # Use existing run directory from checkpoint path
    checkpoint_path = Path(args.resume)
    OUTPUT_DIR = checkpoint_path.parent.parent  # checkpoints/checkpoint.pt -> runs/grokking_YYYYMMDD
    print(f"📂 Resuming into existing directory: {OUTPUT_DIR}")
elif args.run_name:
    OUTPUT_DIR = PROJECT_ROOT / "runs" / args.run_name
    print(f"📂 Using specified run name: {args.run_name}")
else:
    # Create new run directory
    OUTPUT_DIR = PROJECT_ROOT / "runs" / f"grokking_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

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
MAX_ITERS = 1000000  # Very high limit - will stop when grokking detected
LOG_INTERVAL = 10
METRICS_LOG_INTERVAL = 10  # Log basic metrics to JSONL every 10 iters (for dashboard responsiveness)
SAVE_INTERVAL = 500
EVAL_INTERVAL = 10  # Validation + cheap grokking criteria (narrow detection window)
CROSS_MODAL_INTERVAL = 50  # Compute real cross-modal metrics (expensive but critical)

# GPU configuration - Phase 2 uses GPU1, Phase 1 uses GPU0
if torch.cuda.is_available() and torch.cuda.device_count() > 1:
    device = 'cuda:1'
    torch.cuda.set_device(1)
elif torch.cuda.is_available():
    device = 'cuda:0'
    torch.cuda.set_device(0)
else:
    device = 'cpu'

# Grokking detection thresholds
GROKKING_THRESHOLDS = GrokkingThresholds()
GROKKING_SCORE_THRESHOLD = 3  # Stop when ≥3 of 5 criteria met

print(f"\n{'='*80}")
print("PHASE 2: GROKKING STUDY")
print(f"{'='*80}")
print(f"Output: {OUTPUT_DIR}")
print(f"Datasets: {DATASETS_ROOT}")
print(f"Device: {device}")
print(f"Metrics file: {METRICS_FILE}")
if device.startswith('cuda'):
    gpu_id = int(device.split(':')[1]) if ':' in device else 0
    print(f"GPU: {torch.cuda.get_device_name(gpu_id)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(gpu_id).total_memory / 1e9:.1f} GB")
print(f"{'='*80}\n")


# ============================================================================
# MONITORING & LOGGING
# ============================================================================

class GPUMonitor:
    """Monitor GPU metrics via nvidia-smi"""

    def __init__(self, gpu_id: int = 1):
        self.gpu_id = gpu_id

    def get_metrics(self) -> Dict[str, float]:
        """Get GPU utilization and memory"""
        try:
            result = subprocess.run(
                ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
                 '--format=csv,noheader,nounits'],
                capture_output=True, text=True, timeout=2
            )
            if result.returncode == 0:
                lines = result.stdout.strip().split('\n')
                if self.gpu_id < len(lines):
                    gpu_data = lines[self.gpu_id].split(',')
                    return {
                        'gpu_util': float(gpu_data[0]),
                        'gpu_mem_used': float(gpu_data[1]),
                        'gpu_mem_total': float(gpu_data[2])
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

    def __init__(self, metrics_file: Path, gpu_id: int = 1, max_history: int = 1000):
        self.metrics_file = metrics_file
        self.gpu_monitor = GPUMonitor(gpu_id)
        self.system_monitor = SystemMonitor()
        self.max_history = max_history  # Keep only recent N samples to prevent RAM overflow

        # Clear existing metrics file
        if self.metrics_file.exists():
            self.metrics_file.unlink()

        # Initialize history for grokking detection (bounded size)
        self.train_loss_history = []
        self.val_loss_history = []
        self.l3_metrics_history = []
        self.iteration_history = []

    def log(self, iteration: int, train_loss: float, val_loss: Optional[float] = None,
            l3_metrics: Optional[Dict[str, float]] = None,
            grokking_criteria: Optional[Dict[str, bool]] = None,
            grokking_score: Optional[int] = None):
        """Log metrics to JSONL file"""

        # Update history (with bounded size to prevent RAM overflow)
        self.iteration_history.append(iteration)
        self.train_loss_history.append(train_loss)
        if val_loss is not None:
            self.val_loss_history.append(val_loss)
        if l3_metrics is not None:
            self.l3_metrics_history.append(l3_metrics)

        # Trim histories if they exceed max_history (keep most recent)
        if len(self.train_loss_history) > self.max_history:
            self.train_loss_history = self.train_loss_history[-self.max_history:]
        if len(self.val_loss_history) > self.max_history:
            self.val_loss_history = self.val_loss_history[-self.max_history:]
        if len(self.l3_metrics_history) > self.max_history:
            self.l3_metrics_history = self.l3_metrics_history[-self.max_history:]
        if len(self.iteration_history) > self.max_history:
            self.iteration_history = self.iteration_history[-self.max_history:]

        # Gather system metrics
        gpu_metrics = self.gpu_monitor.get_metrics()
        system_metrics = self.system_monitor.get_metrics()

        # Combine all metrics
        metrics = {
            'timestamp': time.time(),
            'iteration': iteration,
            'train_loss': train_loss,
            **gpu_metrics,
            **system_metrics
        }

        # Add validation loss
        if val_loss is not None:
            metrics['val_loss'] = val_loss
            metrics['generalization_gap'] = val_loss - train_loss

        # Add L3 metrics
        if l3_metrics is not None:
            metrics['l3_image'] = l3_metrics.get('image', 0.0)
            metrics['l3_audio'] = l3_metrics.get('audio', 0.0)
            metrics['l3_text'] = l3_metrics.get('text', 0.0)

        # Add grokking detection results
        if grokking_criteria is not None:
            metrics['grokking_criteria'] = grokking_criteria
            metrics['grokking_score'] = grokking_score

            # CRITICAL: Log each criterion individually for retrospective analysis
            # This lets us find "near-grokking" states (e.g., A+B met, but not C)
            metrics['grok_gap_collapse'] = grokking_criteria.get('gap_collapse', False)
            metrics['grok_plateau_drop'] = grokking_criteria.get('plateau_drop', False)
            metrics['grok_sustained_improvement'] = grokking_criteria.get('sustained_improvement', False)
            metrics['grok_cross_modal_transfer'] = grokking_criteria.get('cross_modal_transfer', False)
            metrics['grok_statistical_stability'] = grokking_criteria.get('statistical_stability', False)

        # Convert all numpy types to Python native types for JSON serialization
        metrics = convert_to_python_types(metrics)

        # Append to JSONL file
        with open(self.metrics_file, 'a') as f:
            f.write(json.dumps(metrics) + '\n')


# ============================================================================
# GROKKING DETECTION
# ============================================================================

class GrokkingDetector:
    """Monitor training for grokking phase transition"""

    def __init__(self, thresholds: GrokkingThresholds):
        self.thresholds = thresholds

    def check_criteria(self, metrics_logger: MetricsLogger) -> Tuple[Dict[str, bool], int]:
        """
        Check all 5 grokking criteria.

        Returns:
            Tuple of (criteria_dict, score)
        """
        train_loss = metrics_logger.train_loss_history
        val_loss = metrics_logger.val_loss_history
        l3_metrics = metrics_logger.l3_metrics_history

        criteria = {
            'gap_collapse': False,
            'plateau_drop': False,
            'sustained_improvement': False,
            'cross_modal_transfer': False,
            'statistical_stability': False
        }

        # 1. Gap collapse
        if len(train_loss) > 0 and len(val_loss) > 0:
            criteria['gap_collapse'] = detect_gap_collapse(
                train_loss, val_loss, self.thresholds.gap_threshold
            )

        # 2. Plateau → drop
        if len(val_loss) > self.thresholds.plateau_window + 10:
            detected, _, _ = detect_plateau_drop(
                val_loss, self.thresholds.plateau_window, self.thresholds.drop_threshold
            )
            criteria['plateau_drop'] = detected

        # 3. Sustained improvement
        if len(val_loss) > self.thresholds.trend_window:
            detected, _, _, _ = detect_sustained_improvement(
                val_loss, self.thresholds.trend_window
            )
            criteria['sustained_improvement'] = detected

        # 4. Cross-modal transfer
        if len(l3_metrics) > 50:
            detected, _ = detect_cross_modal_transfer(
                l3_metrics, self.thresholds.transfer_improvement
            )
            criteria['cross_modal_transfer'] = detected

        # 5. Statistical stability
        if len(val_loss) > self.thresholds.stability_window:
            detected, _ = detect_statistical_stability(
                val_loss, self.thresholds.stability_window, self.thresholds.stability_threshold
            )
            criteria['statistical_stability'] = detected

        score = sum(criteria.values())
        return criteria, score


# ============================================================================
# EVALUATION
# ============================================================================

def evaluate_model(model: InstrumentedBDH, dataloader: UnifiedMultimodalDataLoader,
                   split: str, max_samples: int = 100) -> float:
    """
    Evaluate model on train or validation set.

    Args:
        model: BDH model to evaluate
        dataloader: Curriculum dataloader (must have same split loaded)
        split: 'train' or 'val'
        max_samples: Number of batches to evaluate

    Returns:
        Average loss
    """
    model.eval()
    total_loss = 0.0

    with torch.no_grad():
        for _ in range(max_samples):
            x, y, level = dataloader.get_batch()
            logits, loss = model(x, y)
            total_loss += loss.item()

    model.train()
    return total_loss / max_samples


def compute_cross_modal_metrics(model: InstrumentedBDH, dataloader: UnifiedMultimodalDataLoader,
                                max_samples_per_modality: int = 20) -> Dict[str, float]:
    """
    Compute REAL cross-modal metrics by evaluating loss per modality.

    Measures if the model generalizes across modalities:
    - text loss
    - audio loss
    - image loss

    Grokking = all modalities improving together (transfer learning working)

    Args:
        model: BDH model
        dataloader: UnifiedMultimodalDataLoader
        max_samples_per_modality: Samples to evaluate per modality

    Returns:
        Dict with 'text', 'audio', 'image' loss values
    """
    model.eval()

    modality_losses = {
        'text': [],
        'audio': [],
        'image': []
    }

    with torch.no_grad():
        # Sample from each modality
        samples_collected = {mod: 0 for mod in modality_losses.keys()}

        attempts = 0
        max_attempts = max_samples_per_modality * 10  # Safety limit

        while min(samples_collected.values()) < max_samples_per_modality and attempts < max_attempts:
            x, y, modality = dataloader.get_batch()

            if samples_collected[modality] >= max_samples_per_modality:
                attempts += 1
                continue

            # Forward pass
            logits, loss = model(x, y)

            modality_losses[modality].append(loss.item())
            samples_collected[modality] += 1
            attempts += 1

    # Average losses per modality
    metrics = {}
    for modality, losses in modality_losses.items():
        if losses:
            metrics[modality] = sum(losses) / len(losses)
        else:
            metrics[modality] = float('inf')

    model.train()
    return metrics


# ============================================================================
# MAIN TRAINING LOOP
# ============================================================================

def train():
    """Main training loop with grokking detection"""

    print(f"\n{'='*80}")
    print("INITIALIZING TRAINING")
    print(f"{'='*80}\n")

    # Initialize train dataloader
    print("Loading training data...")
    train_loader = UnifiedMultimodalDataLoader(
        datasets_root=DATASETS_ROOT,
        batch_size=BATCH_SIZE,
        block_size=BLOCK_SIZE,
        device=device,
        split='train',
        vocab_size=256
    )

    # Initialize validation dataloader
    print("\nLoading validation data...")
    val_loader = UnifiedMultimodalDataLoader(
        datasets_root=DATASETS_ROOT,
        batch_size=BATCH_SIZE,
        block_size=BLOCK_SIZE,
        device=device,
        split='val',
        vocab_size=256
    )

    # Initialize metrics logger
    gpu_id = int(device.split(':')[1]) if ':' in device and device.startswith('cuda') else 0
    metrics_logger = MetricsLogger(METRICS_FILE, gpu_id)

    # Initialize grokking detector
    grokking_detector = GrokkingDetector(GROKKING_THRESHOLDS)

    # Initialize model
    print("\n🧠 Initializing BDH model (403M parameters)...")
    config = BDHConfig(
        vocab_size=256,
        n_embd=1024,  # 1024 embedding dimension
        n_layer=16,   # 16 layers for deeper abstractions
        n_head=16,    # 16 heads × 64 dim/head = 1024
    )

    model = InstrumentedBDH(config)
    model = model.to(device)
    # NOTE: Do NOT enable_capture() during training - causes RAM overflow
    # Only enable when computing L3 metrics
    # model.enable_capture()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")

    # Save config
    config_dict = {
        'experiment': 'phase2_grokking_study',
        'hypothesis': 'Extended training with uniform curriculum sampling induces grokking',
        'research_question': 'Does consistent data distribution allow phase transition from memorization to generalization?',
        'training_approach': 'Unified 6-level dataset, uniform sampling throughout training',
        'grokking_detection': '5 criteria with automatic stopping (≥3/5)',
        'batch_size': BATCH_SIZE,
        'block_size': BLOCK_SIZE,
        'learning_rate': LEARNING_RATE,
        'max_iters': MAX_ITERS,
        'device': device,
        'model': {
            'n_embd': config.n_embd,
            'n_layer': config.n_layer,
            'n_head': config.n_head,
            'vocab_size': config.vocab_size,
            'n_params': n_params,
        },
        'grokking_thresholds': {
            'gap_threshold': GROKKING_THRESHOLDS.gap_threshold,
            'drop_threshold': GROKKING_THRESHOLDS.drop_threshold,
            'stability_threshold': GROKKING_THRESHOLDS.stability_threshold,
            'transfer_improvement': GROKKING_THRESHOLDS.transfer_improvement,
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
        experiment_name="Phase 2: Grokking Study",
        hypothesis="Extended training with uniform curriculum sampling induces grokking - a phase transition from memorization to true cross-modal reasoning",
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
- **Grokking Detection**: Measured on ENTIRE multimodal dataset

### Grokking Detection
Model will automatically stop when ≥3 of 5 criteria met:
1. **Generalization Gap Collapse**: val_loss - train_loss < 0.05
2. **Plateau → Drop**: Val loss plateaus, then drops >30%
3. **Sustained Improvement**: Negative slope with R² > 0.5
4. **Cross-Modal Transfer**: L3 metrics improve across all modalities
5. **Statistical Stability**: Coefficient of variation < 0.02

### Expected Duration
7-10 days continuous training (with early stopping if grokking detected)

### Dashboard Monitoring
Launch dashboard to monitor grokking metrics:

```bash
cd /home/todd/olympus/models/BDH
python -m src.utils.dashboard.live_monitor \\
    --experiment {OUTPUT_DIR.relative_to(OUTPUT_DIR.parent.parent.parent)} \\
    --port 8051
```

Then visit: http://localhost:8051

The dashboard includes:
- **Grokking Metrics Tab**: Real-time visualization of 5 criteria
- **Grokking Score**: X/5 banner with color-coded status
- **Auto-alert**: Notification when score ≥ 3 (grokking detected)
"""
    )
    print(f"  ✓ README generated: {OUTPUT_DIR / 'README.md'}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # Handle checkpoint resumption
    start_iter = 0
    if args.resume:
        print(f"\n📂 Resuming from checkpoint: {args.resume}")
        checkpoint = torch.load(args.resume, map_location=device)

        model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        start_iter = checkpoint['iteration'] + 1  # Start from next iteration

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
    print(f"Will stop automatically when ≥{GROKKING_SCORE_THRESHOLD}/5 grokking criteria met")
    print()

    start_time = time.time()
    best_grokking_score = 0

    # Create metrics file immediately with initial entry (only if starting fresh)
    if start_iter == 0:
        metrics_logger.log(
            iteration=0,
            train_loss=0.0
        )

    for iter_num in range(start_iter, MAX_ITERS):

        # Training step
        x, y, level = train_loader.get_batch()
        logits, loss = model(x, y)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        train_loss = loss.item()

        # Periodic memory cleanup to prevent RAM/GPU overflow
        if iter_num % 100 == 0:
            if device.startswith('cuda'):
                torch.cuda.empty_cache()
            gc.collect()

        # Console logging
        if iter_num % LOG_INTERVAL == 0:
            elapsed = time.time() - start_time
            print(f"  Iter {iter_num:6d} | Level {level} | Loss: {train_loss:.4f} | "
                  f"Elapsed: {elapsed/3600:.1f}h", end='\r')

        # Validation evaluation and metrics logging
        val_loss = None
        l3_metrics = None
        grokking_criteria = None
        grokking_score = None

        # Basic metrics logging (train loss only, for dashboard responsiveness)
        # Skip if we're about to do full eval logging
        if iter_num % METRICS_LOG_INTERVAL == 0 and iter_num > 0 and iter_num % EVAL_INTERVAL != 0:
            metrics_logger.log(
                iteration=iter_num,
                train_loss=train_loss
            )

        if iter_num % EVAL_INTERVAL == 0 and iter_num > 0:
            # Evaluate on validation set
            val_loss = evaluate_model(model, val_loader, 'val', max_samples=100)

            # Check grokking criteria (BEFORE logging)
            grokking_criteria, grokking_score = grokking_detector.check_criteria(metrics_logger)

            # Update best score
            if grokking_score > best_grokking_score:
                best_grokking_score = grokking_score

            # Log metrics WITH grokking criteria
            metrics_logger.log(
                iteration=iter_num,
                train_loss=train_loss,
                val_loss=val_loss,
                grokking_criteria=grokking_criteria,
                grokking_score=grokking_score
            )

            # Console output
            print(f"\n  📊 Iter {iter_num:6d} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | "
                  f"Gap: {val_loss - train_loss:.4f} | Grokking: {grokking_score}/5")

            # Show which criteria are met
            criteria_status = " | ".join([
                f"{k.replace('_', ' ').title()}: {'✓' if v else '○'}"
                for k, v in grokking_criteria.items()
            ])
            print(f"     {criteria_status}")

            # ALERT: Near-grokking state (2+ criteria met)
            if 2 <= grokking_score < GROKKING_SCORE_THRESHOLD:
                met_criteria = [k for k, v in grokking_criteria.items() if v]
                print(f"     ⚠️  NEAR-GROKKING: {grokking_score}/5 criteria met: {', '.join(met_criteria)}")
                print(f"     📌 Checkpoint saved for retrospective analysis")

                # Save near-grokking checkpoint for later analysis
                near_grok_checkpoint = CHECKPOINTS_DIR / f"near_grokking_iter_{iter_num}_score_{grokking_score}.pt"
                torch.save({
                    'iteration': iter_num,
                    'model_state_dict': model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    'train_loss': train_loss,
                    'val_loss': val_loss,
                    'grokking_score': grokking_score,
                    'grokking_criteria': grokking_criteria,
                }, near_grok_checkpoint)

        # Cross-modal metrics computation (expensive, less frequent)
        if iter_num % CROSS_MODAL_INTERVAL == 0 and iter_num > 0:
            cross_modal_metrics = compute_cross_modal_metrics(model, val_loader, max_samples_per_modality=20)

            # Log with cross-modal metrics
            if val_loss is None:
                val_loss = evaluate_model(model, val_loader, 'val', max_samples=100)

            metrics_logger.log(
                iteration=iter_num,
                train_loss=train_loss,
                val_loss=val_loss,
                l3_metrics=cross_modal_metrics,
                grokking_criteria=grokking_criteria,
                grokking_score=grokking_score
            )

            print(f"     Cross-Modal: Image={cross_modal_metrics['image']:.3f}, "
                  f"Audio={cross_modal_metrics['audio']:.3f}, Text={cross_modal_metrics['text']:.3f}")

        # Checkpoint saving
        if iter_num % SAVE_INTERVAL == 0 and iter_num > 0:
            checkpoint_path = CHECKPOINTS_DIR / f"checkpoint_iter_{iter_num}.pt"
            torch.save({
                'iteration': iter_num,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'grokking_score': grokking_score,
                'grokking_criteria': grokking_criteria,
                'config': config_dict,
            }, checkpoint_path)
            print(f"\n  💾 Checkpoint saved: {checkpoint_path.name}")

        # Check for grokking detection (auto-stop)
        if grokking_score is not None and grokking_score >= GROKKING_SCORE_THRESHOLD:
            print(f"\n\n{'='*80}")
            print("🎉 GROKKING DETECTED!")
            print(f"{'='*80}")
            print(f"Score: {grokking_score}/5 criteria met")
            print(f"Iteration: {iter_num}")
            print(f"Training time: {(time.time() - start_time) / 3600:.1f} hours")
            print()
            print("Criteria met:")
            for criterion, status in grokking_criteria.items():
                icon = "✓" if status else "○"
                print(f"  {icon} {criterion.replace('_', ' ').title()}")
            print(f"\n{'='*80}")

            # Save final checkpoint
            final_checkpoint = CHECKPOINTS_DIR / "checkpoint_grokking_detected.pt"
            torch.save({
                'iteration': iter_num,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'train_loss': train_loss,
                'val_loss': val_loss,
                'grokking_score': grokking_score,
                'grokking_criteria': grokking_criteria,
                'config': config_dict,
            }, final_checkpoint)
            print(f"\n  💾 Final checkpoint: {final_checkpoint.name}")

            break

    # Training complete (either grokking or max iters)
    elapsed_hours = (time.time() - start_time) / 3600

    print(f"\n\n{'='*80}")
    print("TRAINING COMPLETE")
    print(f"{'='*80}")
    print(f"Total iterations: {iter_num}")
    print(f"Training time: {elapsed_hours:.1f} hours ({elapsed_hours/24:.1f} days)")
    print(f"Best grokking score: {best_grokking_score}/5")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Metrics file: {METRICS_FILE}")
    print(f"\nLaunch dashboard:")
    print(f"  python -m src.utils.dashboard.live_monitor \\")
    print(f"      --experiment {OUTPUT_DIR.relative_to(OUTPUT_DIR.parent.parent.parent)} \\")
    print(f"      --port 8051")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    train()
