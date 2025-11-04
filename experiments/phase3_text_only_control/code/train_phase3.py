#!/usr/bin/env python3
"""
Phase 3: Text-Only Control with Curriculum Cycling

Tests two hypotheses:
1. Dense activation in Phase 1/2 is due to multimodal complexity
2. Curriculum cycling (vs random sampling) induces sparse representations

Key innovations:
- TEXT ONLY: No audio, no images (control for modality)
- CURRICULUM CYCLING: Sequential L0→L5 presentation (not random!)
- Two-phase training:
  Phase 3a: Train to 90% convergence, save checkpoint
  Phase 3b: Continue from 90% → grokking (≥3/5 criteria)

Created: 2025-11-03
"""

import sys
import os
import json
import time
import subprocess
import argparse
import gc
from pathlib import Path
from typing import Any, Dict, List, Tuple, Optional
from datetime import datetime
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

# Import hierarchical compositor dataloader
from hierarchical_compositor_dataloader import HierarchicalCompositorDataLoader

# Import grokking detection functions
from src.utils.dashboard.components.grokking_metrics import (
    detect_gap_collapse,
    detect_plateau_drop,
    detect_sustained_improvement,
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
    """Convert numpy types to Python native types for JSON serialization."""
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

# Parse command-line arguments
parser = add_clean_start_argument(argparse.ArgumentParser(
    description='Phase 3: Text-Only Control with Curriculum Cycling'
))
parser.add_argument('--resume', type=str, default=None,
                    help='Resume from checkpoint (path to .pt file)')
parser.add_argument('--run-name', type=str, default=None,
                    help='Run directory name (if not specified, generates timestamp)')
parser.add_argument('--phase', type=str, choices=['3a', '3b'], default='3a',
                    help='Phase 3a (90%% convergence) or 3b (grokking)')
parser.add_argument('--convergence-threshold', type=float, default=0.90,
                    help='Convergence threshold (train_loss = initial_loss * (1 - threshold))')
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
    phase_name = f"phase3{args.phase}" if args.phase else "phase3"
    OUTPUT_DIR = PROJECT_ROOT / "runs" / f"{phase_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

# Create directory if not resuming
if not args.resume:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    handle_clean_start(OUTPUT_DIR, args.clean_start)

METRICS_FILE = OUTPUT_DIR / "metrics.jsonl"
CHECKPOINTS_DIR = OUTPUT_DIR / "checkpoints"
CHECKPOINTS_DIR.mkdir(exist_ok=True)

# Training configuration
BATCH_SIZE = 1
BLOCK_SIZE = 256
LEARNING_RATE = 1e-3
MAX_ITERS = 50000  # Will stop at convergence or grokking
LOG_INTERVAL = 10
METRICS_LOG_INTERVAL = 10
SAVE_INTERVAL = 500
EVAL_INTERVAL = 10

# GPU configuration - Phase 3 uses GPU0 (Phase 2 on GPU1)
if torch.cuda.is_available():
    device = 'cuda:0'
    torch.cuda.set_device(0)
else:
    device = 'cpu'

# Grokking detection thresholds (for Phase 3b)
GROKKING_THRESHOLDS = GrokkingThresholds()
GROKKING_SCORE_THRESHOLD = 3  # Stop when ≥3 of 4 criteria met (no cross-modal for text-only)

print(f"\n{'='*80}")
print(f"PHASE 3: TEXT-ONLY CONTROL (Phase {args.phase.upper()})")
print(f"{'='*80}")
print(f"Output: {OUTPUT_DIR}")
print(f"Datasets: {DATASETS_ROOT}")
print(f"Device: {device}")
print(f"Mode: {'90% Convergence' if args.phase == '3a' else 'Grokking Detection'}")
print(f"Convergence threshold: {args.convergence_threshold*100}%")
if device.startswith('cuda'):
    gpu_id = int(device.split(':')[1]) if ':' in device else 0
    print(f"GPU: {torch.cuda.get_device_name(gpu_id)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(gpu_id).total_memory / 1e9:.1f} GB")
print(f"{'='*80}\n")

# ============================================================================
# MODEL CONFIGURATION
# ============================================================================

config = BDHConfig(
    vocab_size=256,  # Byte-level
    n_embd=1024,     # 1024 embedding dimension
    n_layer=16,      # 16 layers for deeper abstractions
    n_head=16,       # 16 heads × 64 dim/head = 1024
)

# Will calculate actual model size after initialization

# ============================================================================
# DATA LOADING
# ============================================================================

print(f"\nInitializing hierarchical compositor dataloader...")
train_loader = HierarchicalCompositorDataLoader(
    datasets_root=DATASETS_ROOT,
    batch_size=BATCH_SIZE,
    block_size=BLOCK_SIZE,
    device=device,
    vocab_size=config.vocab_size,
    l2_vocab_subset_size=10000  # 10k words per iteration from 50k vocab
)

# Print compositor info
compositor_info = train_loader.get_info()
print(f"\nHierarchical Compositor Statistics:")
print(f"  Layers: {compositor_info['num_layers']}")
print(f"  Total samples: {compositor_info['total_samples']:,}")
print(f"  Strategy: {compositor_info['strategy']}")
for layer_info in compositor_info['layers']:
    rotation = " [ROTATION]" if layer_info['rotation'] else ""
    print(f"    L{layer_info['level']} - {layer_info['name']:15s}: {layer_info['samples']:,} samples{rotation}")

# ============================================================================
# MODEL INITIALIZATION
# ============================================================================

print(f"\nInitializing model...")
model = InstrumentedBDH(config)
model = model.to(device)

# Count actual parameters
n_params = sum(p.numel() for p in model.parameters())
print(f"  Parameters: {n_params:,} ({n_params/1e6:.1f}M)")

# Create config dict for saving
config_dict = {
    'vocab_size': config.vocab_size,
    'n_embd': config.n_embd,
    'n_layer': config.n_layer,
    'n_head': config.n_head,
    'dropout': config.dropout,
    'mlp_internal_dim_multiplier': config.mlp_internal_dim_multiplier,
}

# Load checkpoint if resuming
start_iter = 0
initial_loss = None
best_val_loss = float('inf')
grokking_history = {
    'gap_collapse': [],
    'plateau_drop': [],
    'sustained_improvement': [],
    'statistical_stability': [],
    'scores': []
}

if args.resume:
    print(f"Loading checkpoint: {args.resume}")
    checkpoint = torch.load(args.resume, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    start_iter = checkpoint.get('iteration', 0)
    initial_loss = checkpoint.get('initial_loss')
    best_val_loss = checkpoint.get('best_val_loss', float('inf'))
    if 'grokking_history' in checkpoint:
        grokking_history = checkpoint['grokking_history']
    print(f"  Resumed from iteration {start_iter}")
    print(f"  Initial loss: {initial_loss}")
    print(f"  Best val loss: {best_val_loss}")

# Optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
if args.resume and 'optimizer_state_dict' in checkpoint:
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    print(f"  Optimizer state loaded")

# ============================================================================
# TRAINING FUNCTIONS
# ============================================================================

def estimate_loss(eval_iters=50):
    """Estimate loss on training and validation data."""
    model.eval()
    losses = []

    with torch.no_grad():
        for _ in range(eval_iters):
            x, y, metadata = train_loader.get_batch()
            logits, loss = model(x, y)
            losses.append(loss.item())

    model.train()
    return np.mean(losses), np.std(losses)

def save_checkpoint(iteration, loss, val_loss, is_convergence=False, is_grokked=False, grokking_score=0):
    """Save model checkpoint."""
    checkpoint = {
        'iteration': iteration,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config_dict,
        'train_loss': loss,
        'val_loss': val_loss,
        'initial_loss': initial_loss,
        'best_val_loss': best_val_loss,
        'grokking_history': grokking_history,
        'compositor_info': compositor_info,
    }

    if is_convergence:
        ckpt_path = CHECKPOINTS_DIR / f"convergence90_iter_{iteration}.pt"
        print(f"\n💾 Saving 90% convergence checkpoint: {ckpt_path.name}")
    elif is_grokked:
        ckpt_path = CHECKPOINTS_DIR / f"grokked_iter_{iteration}_score_{grokking_score}.pt"
        print(f"\n💾 Saving grokking checkpoint: {ckpt_path.name}")
    else:
        ckpt_path = CHECKPOINTS_DIR / f"checkpoint_iter_{iteration}.pt"

    torch.save(checkpoint, ckpt_path)
    return ckpt_path

def log_metrics(iteration, loss, val_loss, lr, gpu_util, gpu_mem, metadata, grokking_data=None):
    """Log metrics to JSONL file."""
    metrics_dict = {
        'iteration': iteration,
        'timestamp': time.time(),
        'train_loss': float(loss),
        'val_loss': float(val_loss),
        'learning_rate': lr,
        'gpu_utilization': gpu_util,
        'gpu_memory_used': gpu_mem,
        'compositor_iteration': metadata.get('iteration'),  # Different from training iteration
        'composition': metadata.get('composition'),
        'layers_presented': metadata.get('layers_presented'),
        'l2_vocab_offset': metadata.get('l2_vocab_offset'),
    }

    if grokking_data:
        metrics_dict['grokking'] = convert_to_python_types(grokking_data)

    with open(METRICS_FILE, 'a') as f:
        json.dump(metrics_dict, f)
        f.write('\n')

def get_gpu_stats():
    """Get GPU utilization and memory."""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used',
             '--format=csv,noheader,nounits', '-i', '0'],
            capture_output=True, text=True, timeout=2
        )
        if result.returncode == 0:
            gpu_util, gpu_mem = result.stdout.strip().split(',')
            return float(gpu_util), float(gpu_mem)
    except:
        pass
    return 0.0, 0.0

# ============================================================================
# TRAINING LOOP
# ============================================================================

print(f"\n{'='*80}")
print("Starting Training")
print(f"{'='*80}\n")

# Generate README
if not args.resume:
    generate_experiment_readme(
        output_dir=OUTPUT_DIR,
        config=config_dict,
        experiment_name=f"Phase 3{args.phase.upper()}: Text-Only Control",
        hypothesis="Curriculum cycling with text-only training induces sparse representations",
        architecture_notes=f"{n_params/1e6:.1f}M parameters, curriculum cycling L0→L5"
    )

model.train()
train_losses = []
val_losses = []
t0 = time.time()

for iteration in range(start_iter, MAX_ITERS):
    # Get batch (curriculum cycling)
    x, y, metadata = train_loader.get_batch()

    # Forward pass
    logits, loss = model(x, y)

    # Backward pass
    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    # Track losses
    train_losses.append(loss.item())

    # Advance compositor iteration (rotates L2, advances L3+)
    train_loader.advance_iteration()

    # Set initial loss on first iteration
    if iteration == 0 and initial_loss is None:
        initial_loss = loss.item()
        print(f"📊 Initial loss: {initial_loss:.4f}")
        print(f"   Target (90%): {initial_loss * 0.10:.4f}")

    # Periodic logging
    if iteration % LOG_INTERVAL == 0:
        lossf = loss.item()
        dt = time.time() - t0
        t0 = time.time()
        tokens_per_sec = (BATCH_SIZE * BLOCK_SIZE * LOG_INTERVAL) / dt

        print(f"iter {iteration:6d} | loss {lossf:.4f} | "
              f"{metadata['composition']:12s} | "
              f"layers {metadata['layers_presented']:1d} | "
              f"L2@{metadata['l2_vocab_offset']:5d} | "
              f"{tokens_per_sec:.0f} tok/s")

    # Evaluation
    if iteration % EVAL_INTERVAL == 0 and iteration > 0:
        val_loss, val_std = estimate_loss(eval_iters=20)
        val_losses.append(val_loss)

        gpu_util, gpu_mem = get_gpu_stats()

        # Check for convergence (Phase 3a)
        # IMPORTANT: Must train for at least 1000 iterations AND check validation loss
        if args.phase == '3a' and initial_loss is not None and iteration >= 1000:
            current_train_loss = np.mean(train_losses[-50:]) if len(train_losses) >= 50 else np.mean(train_losses)
            convergence_pct = (1 - current_train_loss / initial_loss)

            # Also check validation loss for real convergence (not overfitting)
            if len(val_losses) >= 5:
                current_val_loss = np.mean(val_losses[-5:])
                train_val_gap = abs(current_train_loss - current_val_loss)

                # Converged if: train loss low AND val loss low AND gap small
                if (convergence_pct >= args.convergence_threshold and
                    current_val_loss <= initial_loss * 0.15 and  # Val also converged
                    train_val_gap <= 0.1):  # Not overfitting

                    print(f"\n🎯 90% CONVERGENCE REACHED!")
                    print(f"   Initial loss: {initial_loss:.4f}")
                    print(f"   Train loss: {current_train_loss:.4f}")
                    print(f"   Val loss: {current_val_loss:.4f}")
                    print(f"   Train/Val gap: {train_val_gap:.4f}")
                    print(f"   Convergence: {convergence_pct*100:.1f}%")

                    save_checkpoint(iteration, current_train_loss, current_val_loss, is_convergence=True)
                    print(f"\n✅ Phase 3a complete! Ready for Phase 3b (grokking)")
                    break

        # Check for grokking (Phase 3b)
        grokking_data = None
        if args.phase == '3b' and len(train_losses) >= 100 and len(val_losses) >= 10:
            gap = np.mean(train_losses[-10:]) - val_loss

            # Detect grokking criteria (4 criteria for text-only, no cross-modal)
            gap_collapse = detect_gap_collapse(train_losses, val_losses, GROKKING_THRESHOLDS)
            plateau_drop = detect_plateau_drop(val_losses, GROKKING_THRESHOLDS)
            sustained = detect_sustained_improvement(val_losses, GROKKING_THRESHOLDS)
            stable = detect_statistical_stability(val_losses, GROKKING_THRESHOLDS)

            # Track history
            grokking_history['gap_collapse'].append(gap_collapse)
            grokking_history['plateau_drop'].append(plateau_drop)
            grokking_history['sustained_improvement'].append(sustained)
            grokking_history['statistical_stability'].append(stable)

            grokking_score = sum([gap_collapse, plateau_drop, sustained, stable])
            grokking_history['scores'].append(grokking_score)

            grokking_data = {
                'gap_collapse': gap_collapse,
                'plateau_drop': plateau_drop,
                'sustained_improvement': sustained,
                'statistical_stability': stable,
                'score': grokking_score,
                'gap': gap
            }

            if grokking_score >= GROKKING_SCORE_THRESHOLD:
                print(f"\n🔥 GROKKING DETECTED! Score: {grokking_score}/4")
                save_checkpoint(iteration, np.mean(train_losses[-10:]), val_loss,
                              is_grokked=True, grokking_score=grokking_score)
                print(f"\n✅ Phase 3b complete! Model has grokked.")
                break

        # Log metrics
        log_metrics(iteration, np.mean(train_losses[-10:]), val_loss,
                   LEARNING_RATE, gpu_util, gpu_mem, metadata, grokking_data)

        # Update best val loss
        if val_loss < best_val_loss:
            best_val_loss = val_loss

    # Periodic checkpoints
    if iteration % SAVE_INTERVAL == 0 and iteration > 0:
        save_checkpoint(iteration, np.mean(train_losses[-10:]), val_losses[-1] if val_losses else float('inf'))

    # Memory cleanup
    if iteration % 100 == 0:
        gc.collect()
        if device.startswith('cuda'):
            torch.cuda.empty_cache()

print(f"\n{'='*80}")
print("Training Complete!")
print(f"{'='*80}")
print(f"Final iteration: {iteration}")
print(f"Best val loss: {best_val_loss:.4f}")
print(f"Output directory: {OUTPUT_DIR}")
print(f"{'='*80}\n")
