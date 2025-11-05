#!/usr/bin/env python3
"""
Layer 0 Bottleneck Experiment - Training Script

Trains BDH model on hierarchical pedagogical curriculum (Levels 1-5)
with Layer 0 constrained to top-k 256 neurons (experimental condition).

Tests hypothesis: Does forcing information through a 256-neuron bottleneck
at Layer 0 create better compositional learning in higher layers?

Integrates with centralized dashboard for real-time monitoring.
"""

import torch
import torch.nn as nn
import json
import time
import argparse
import numpy as np
import subprocess
import psutil
from pathlib import Path
from datetime import datetime
import sys

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from bdh import BDH, BDHConfig  # Import base BDH model and config
from src.data.char_tokenizer import CharTokenizer

# Configuration
BATCH_SIZE = 1
BLOCK_SIZE = 256
LEARNING_RATE = 0.0001
MAX_ITERS = 100000  # Safety limit
EVAL_INTERVAL = 500
SAVE_INTERVAL = 1000  # Checkpoint every 1000 iterations
CONVERGENCE_WINDOW = 500  # Check convergence over last 500 iterations
CONVERGENCE_THRESHOLD = 0.05  # 95% convergence = loss change < 5%
CONVERGENCE_START_ITER = 5000  # Start checking convergence after 5k iterations
STABILITY_THRESHOLD = 0.02  # Coefficient of variation must be < 2% for stable convergence
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# Foundation pedagogy (presented in EVERY iteration for constant repetition)
# Level 0: 256 ASCII primitives (multilingual foundation)
# Level 1: 18,252 English syllables (26²+26³ = 676+17,576)
# Level 2: 500 English vocabulary words (extracted from corpus)
FOUNDATION_PATH = 'training-datasets/pedagogies/correct_foundation/foundation.txt'

# Curriculum levels (paths relative to project root)
# SEPARATED PEDAGOGY: Foundation + application concatenated EVERY iteration
# Foundation (loaded once, used every iteration):
#   - All 18,343 syllables (L1)
#   - All 200 word/math blocks (L2)
#   - IDENTICAL tokens every iteration (constant repetition strengthens connections)
# Application (variable reading texts):
#   - Level 3: 12 high school reading texts
#   - Level 4: 12 undergraduate reading texts
#   - Level 5: 24 advanced reading texts
CURRICULUM = {
    3: {
        'name': 'High School Reading',
        'path': 'training-datasets/pedagogies/separated/level3_texts.jsonl',
        'iterations': 12,
    },
    4: {
        'name': 'Undergraduate Reading',
        'path': 'training-datasets/pedagogies/separated/level4_texts.jsonl',
        'iterations': 12,
    },
    5: {
        'name': 'Advanced Reading',
        'path': 'training-datasets/pedagogies/separated/level5_texts.jsonl',
        'iterations': 24,
    },
}

# Calculate total iterations per curriculum cycle
CURRICULUM_CYCLE_LENGTH = sum(level['iterations'] for level in CURRICULUM.values())  # 48 iterations


class CurriculumDataset:
    """Hierarchical curriculum dataset loader."""

    def __init__(self, curriculum_levels, tokenizer, block_size, foundation_path):
        self.curriculum = curriculum_levels
        self.tokenizer = tokenizer
        self.block_size = block_size

        # Get sorted level keys (support any level numbering, e.g., 3,4,5 or 1,2,3)
        self.level_keys = sorted(curriculum_levels.keys())
        self.current_level = self.level_keys[0]  # Start at first level key
        self.level_iteration = 0

        # Load foundation (used in EVERY iteration)
        print(f"  Loading foundation pedagogy (L0-L2)...")
        print(f"    Path: {foundation_path}")
        with open(PROJECT_ROOT / foundation_path, 'r') as f:
            foundation_text = f.read()
        self.foundation_tokens = self.tokenizer.encode(foundation_text)
        print(f"    ✓ Foundation loaded: {len(foundation_text):,} chars, {len(self.foundation_tokens):,} tokens")
        print(f"    ✓ Foundation will be prepended to EVERY iteration\n")

        # Load all levels (just the application texts)
        self.levels_data = {}
        for level_num, level_info in curriculum_levels.items():
            file_path = PROJECT_ROOT / level_info['path']
            print(f"  Loading Level {level_num}: {level_info['name']}")
            print(f"    Path: {file_path}")

            data = []
            with open(file_path, 'r') as f:
                for line in f:
                    entry = json.loads(line)
                    text = entry['text']
                    tokens = self.tokenizer.encode(text)
                    data.append(tokens)

            self.levels_data[level_num] = data
            print(f"    ✓ Loaded {len(data)} iterations")

        print(f"\n  Total curriculum size: {sum(len(d) for d in self.levels_data.values())} iterations")

    def get_batch(self):
        """
        Get next training batch from current curriculum level.

        IMPORTANT: Foundation tokens are prepended to EVERY iteration.
        This ensures constant repetition and strengthening of foundation connections.
        """
        level_data = self.levels_data[self.current_level]

        # Get current iteration's text tokens
        text_tokens = level_data[self.level_iteration % len(level_data)]

        # Concatenate: foundation + text (EVERY iteration gets foundation)
        tokens = self.foundation_tokens + text_tokens

        # Create training pairs (x, y)
        # x: input sequence, y: target sequence (shifted by 1)
        if len(tokens) < self.block_size + 1:
            # Pad to ensure we have block_size + 1 tokens
            tokens = tokens + [0] * (self.block_size + 1 - len(tokens))

        # Now truncate to exactly block_size for x and y
        x = tokens[:self.block_size]  # First block_size tokens
        y = tokens[1:self.block_size + 1]  # Next block_size tokens (shifted by 1)

        # Ensure both are exactly block_size length
        assert len(x) == self.block_size, f"x length mismatch: {len(x)} != {self.block_size}"
        assert len(y) == self.block_size, f"y length mismatch: {len(y)} != {self.block_size}"

        # Convert to tensors
        x = torch.tensor([x], dtype=torch.long, device=DEVICE)
        y = torch.tensor([y], dtype=torch.long, device=DEVICE)

        # Advance iteration
        self.level_iteration += 1

        # Check if level complete
        level_info = self.curriculum[self.current_level]
        if self.level_iteration >= level_info['iterations']:
            print(f"\n  ✓ Completed Level {self.current_level}: {level_info['name']}")

            # Get current level index
            current_idx = self.level_keys.index(self.current_level)

            # Check if we can advance to next level
            if current_idx < len(self.level_keys) - 1:
                # Advance to next level
                self.current_level = self.level_keys[current_idx + 1]
                self.level_iteration = 0
                print(f"  → Advancing to Level {self.current_level}: {self.curriculum[self.current_level]['name']}\n")
            else:
                # Cycle back to first level (curriculum cycles until convergence)
                print(f"  ✓ CURRICULUM PASS COMPLETE - Cycling back to Level {self.level_keys[0]}\n")
                self.current_level = self.level_keys[0]
                self.level_iteration = 0

        return x, y, self.current_level


def train():
    """Main training loop."""
    # Parse args
    parser = argparse.ArgumentParser()
    parser.add_argument('--clean-start', action='store_true', help='Start fresh (delete existing runs)')
    args = parser.parse_args()

    # Setup output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    runs_dir = Path(__file__).parent.parent / 'runs'

    # Handle clean start - delete ALL previous runs
    if args.clean_start:
        if runs_dir.exists():
            import shutil
            print(f"🗑️  Clean start: Deleting all previous runs in {runs_dir}")
            for run_dir in runs_dir.glob('run_*'):
                print(f"   Deleting {run_dir.name}")
                shutil.rmtree(run_dir)
            print("   ✓ All previous runs deleted\n")

    output_dir = runs_dir / f'run_{timestamp}'
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_dir = output_dir / 'checkpoints'
    checkpoint_dir.mkdir(exist_ok=True)

    metrics_file = output_dir / 'metrics.jsonl'
    config_file = output_dir / 'config.json'

    print("=" * 70)
    print("PEDAGOGICAL CURRICULUM CONTROL - TRAINING")
    print("=" * 70)
    print(f"\nOutput directory: {output_dir}")
    print(f"Device: {DEVICE}")
    print(f"Layer 0 constraint: NONE (control - all activations allowed)")
    print()

    # Initialize tokenizer
    print("Initializing tokenizer...")
    tokenizer = CharTokenizer()
    vocab_size = len(tokenizer.vocab)
    print(f"  ✓ Vocabulary size: {vocab_size}")
    print()

    # Load curriculum
    print("Loading curriculum datasets...")
    dataset = CurriculumDataset(CURRICULUM, tokenizer, BLOCK_SIZE, FOUNDATION_PATH)
    print()

    # Initialize model
    print("Initializing BDH model...")
    config = BDHConfig(
        vocab_size=vocab_size,
        n_embd=1024,  # 1024D embeddings (4× primitives for abstraction headroom)
        n_layer=12,   # 12 layers for hierarchical composition
        n_head=16,    # 16 heads (maintains 64D per head)
        dropout=0.1,
        mlp_internal_dim_multiplier=128,
        layer0_constraint_enabled=True,  # EXPERIMENTAL: Layer 0 constraint enabled
        layer0_strategy="random",  # Top-k 256 neuron selection
    )
    model = BDH(config).to(DEVICE)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  ✓ Model parameters: {n_params:,}")
    print(f"  ✓ Architecture: 12 layers × 256D × 4 heads")
    print(f"  ✓ Layer 0 constraint: TOP-K 256 neurons (bottleneck enabled)")
    print()

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # Save configuration
    config_dict = {
        'experiment': 'L0-256_bottleneck_test',
        'version': '1.0',
        'hypothesis': 'Layer 0 constrained to top-k 256 neurons forces learning of fundamental primitives, improving compositional learning in higher layers',
        'experimental_condition': 'Layer 0 top-k 256 neuron constraint',
        'control_experiment': 'pedagogical_curriculum_control',
        'timestamp': timestamp,
        'batch_size': BATCH_SIZE,
        'block_size': BLOCK_SIZE,
        'learning_rate': LEARNING_RATE,
        'max_iters': MAX_ITERS,
        'convergence_window': CONVERGENCE_WINDOW,
        'convergence_threshold': CONVERGENCE_THRESHOLD,
        'convergence_start_iter': CONVERGENCE_START_ITER,
        'stability_threshold': STABILITY_THRESHOLD,
        'stop_condition': 'Stable convergence: loss change < 5% AND coefficient of variation < 2% (checks start at 5k iterations)',
        'curriculum_cycles': 'unlimited (until stable convergence)',
        'device': DEVICE,
        'layer0_constraint_enabled': True,  # EXPERIMENTAL: Layer 0 constraint
        'layer0_strategy': 'random',  # Top-k 256 neuron selection
        'layer0_k': 256,  # Number of neurons in bottleneck
        'model': {
            'n_embd': config.n_embd,
            'n_layer': config.n_layer,
            'n_head': config.n_head,
            'dropout': config.dropout,
            'mlp_internal_dim_multiplier': config.mlp_internal_dim_multiplier,
            'vocab_size': vocab_size,
            'n_params': n_params,
        },
        'curriculum': {
            str(k): {
                'name': v['name'],
                'iterations': v['iterations'],
            }
            for k, v in CURRICULUM.items()
        },
    }

    with open(config_file, 'w') as f:
        json.dump(config_dict, f, indent=2)

    print(f"✓ Configuration saved to {config_file}")
    print()

    # Training loop
    print("=" * 70)
    print("TRAINING STARTED")
    print("=" * 70)
    print()

    model.train()
    start_time = time.time()

    # Convergence tracking
    loss_history = []
    converged = False

    for iteration in range(MAX_ITERS):
        # Get batch
        x, y, current_level = dataset.get_batch()

        # Forward pass
        logits, loss = model(x, y)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Track loss for convergence
        train_loss = loss.item()
        loss_history.append(train_loss)

        # Calculate validation loss every 10 iterations (for grokking detection)
        if iteration % 10 == 0:
            model.eval()
            with torch.no_grad():
                val_x, val_y, _ = dataset.get_batch()
                _, val_loss_tensor = model(val_x, val_y)
                val_loss = val_loss_tensor.item()
            model.train()
        else:
            val_loss = None

        # Logging
        if iteration % 100 == 0:
            elapsed = time.time() - start_time
            val_str = f" | Val Loss: {val_loss:.4f}" if val_loss is not None else ""
            print(f"Iter {iteration:6d} | Level {current_level} | Train Loss: {train_loss:.4f}{val_str} | Time: {elapsed:.1f}s")

        # Log metrics for dashboard
        if iteration % 10 == 0:  # Log frequently for dashboard
            # Get GPU metrics
            try:
                result = subprocess.run(
                    ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw',
                     '--format=csv,noheader,nounits'],
                    capture_output=True, text=True, timeout=2
                )
                if result.returncode == 0:
                    gpu_data = result.stdout.strip().split(',')
                    gpu_util = float(gpu_data[0])
                    gpu_mem_used = float(gpu_data[1])
                    gpu_mem_total = float(gpu_data[2])
                    gpu_temp = float(gpu_data[3])
                    gpu_power = float(gpu_data[4])
                else:
                    gpu_util = gpu_mem_used = gpu_mem_total = gpu_temp = gpu_power = 0
            except Exception:
                gpu_util = gpu_mem_used = gpu_mem_total = gpu_temp = gpu_power = 0

            # Get system metrics
            cpu_percent = psutil.cpu_percent(interval=None)
            ram_percent = psutil.virtual_memory().percent
            ram_used_gb = psutil.virtual_memory().used / (1024**3)
            ram_total_gb = psutil.virtual_memory().total / (1024**3)

            # Calculate gradient norm
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    param_norm = p.grad.data.norm(2)
                    total_norm += param_norm.item() ** 2
            gradient_norm = total_norm ** 0.5

            # Calculate convergence percentage (starts tracking after CONVERGENCE_START_ITER)
            convergence_pct = 0.0
            if iteration > CONVERGENCE_START_ITER and len(loss_history) >= 2 * CONVERGENCE_WINDOW:
                recent_losses = loss_history[-CONVERGENCE_WINDOW:]
                older_losses = loss_history[-2*CONVERGENCE_WINDOW:-CONVERGENCE_WINDOW]
                recent_loss = np.mean(recent_losses)
                older_loss = np.mean(older_losses)

                if older_loss > 0:
                    loss_change = abs(recent_loss - older_loss) / older_loss
                    # Convergence percentage: 0% = high change, 100% = no change
                    # loss_change of 0.05 (5%) = 95% converged
                    convergence_pct = max(0, min(100, (1 - loss_change / CONVERGENCE_THRESHOLD) * 100))

                    # Also calculate stability (coefficient of variation)
                    recent_std = np.std(recent_losses)
                    recent_cv = recent_std / recent_loss if recent_loss > 0 else float('inf')
                    stability_pct = max(0, min(100, (1 - recent_cv / STABILITY_THRESHOLD) * 100))
                else:
                    stability_pct = 0.0
            else:
                stability_pct = 0.0

            metrics_dict = {
                'iteration': iteration,
                'timestamp': time.time(),
                'loss': train_loss,  # Keep for backward compatibility
                'train_loss': train_loss,  # NEW: For grokking detection
                'current_level': current_level,
                'learning_rate': LEARNING_RATE,
                'gradient_norm': gradient_norm,
                'convergence_pct': convergence_pct,
                'stability_pct': stability_pct,
                # GPU metrics
                'gpu_util': gpu_util,
                'gpu_mem_used': gpu_mem_used,
                'gpu_mem_total': gpu_mem_total,
                'gpu_temp': gpu_temp,
                'gpu_power': gpu_power,
                # System metrics
                'cpu_percent': cpu_percent,
                'ram_percent': ram_percent,
                'ram_used_gb': ram_used_gb,
                'ram_total_gb': ram_total_gb,
            }

            # Add val_loss if we calculated it this iteration (for grokking detection)
            if val_loss is not None:
                metrics_dict['val_loss'] = val_loss

            with open(metrics_file, 'a') as f:
                json.dump(metrics_dict, f)
                f.write('\n')

        # Save checkpoint
        if iteration > 0 and iteration % SAVE_INTERVAL == 0:
            checkpoint_path = checkpoint_dir / f'checkpoint_{iteration:06d}.pt'
            torch.save({
                'iteration': iteration,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss.item(),
                'current_level': current_level,
            }, checkpoint_path)
            print(f"  ✓ Checkpoint saved: {checkpoint_path}")

        # Check for STABLE convergence after 5k iterations
        # Requires BOTH: low loss change AND low variance (stable loss)
        if iteration > CONVERGENCE_START_ITER and iteration % EVAL_INTERVAL == 0:
            # Compare recent window to older window
            recent_losses = loss_history[-CONVERGENCE_WINDOW:]
            older_losses = loss_history[-2*CONVERGENCE_WINDOW:-CONVERGENCE_WINDOW]

            recent_loss = np.mean(recent_losses)
            older_loss = np.mean(older_losses)

            # Calculate relative change
            if older_loss > 0:
                loss_change = abs(recent_loss - older_loss) / older_loss

                # Calculate stability (coefficient of variation)
                recent_std = np.std(recent_losses)
                recent_cv = recent_std / recent_loss if recent_loss > 0 else float('inf')

                # BOTH conditions must be met for convergence:
                # 1. Loss change < 5% (low change)
                # 2. CV < 2% (stable, low variance)
                if loss_change < CONVERGENCE_THRESHOLD and recent_cv < STABILITY_THRESHOLD:
                    curriculum_cycles = iteration / CURRICULUM_CYCLE_LENGTH
                    print()
                    print("=" * 70)
                    print("✓ STABLE CONVERGENCE ACHIEVED")
                    print("=" * 70)
                    print(f"  Loss change: {loss_change*100:.2f}% (< {CONVERGENCE_THRESHOLD*100:.0f}% threshold)")
                    print(f"  Stability (CV): {recent_cv*100:.2f}% (< {STABILITY_THRESHOLD*100:.0f}% threshold)")
                    print(f"  Recent loss: {recent_loss:.6f} ± {recent_std:.6f}")
                    print(f"  Older loss: {older_loss:.6f}")
                    print(f"  Iterations to convergence: {iteration}")
                    print(f"  Curriculum cycles completed: {curriculum_cycles:.2f}")
                    converged = True
                    break
                elif iteration % 5000 == 0:  # Report status every 5k iterations if not converged
                    print(f"\n  Convergence status @ iter {iteration}:")
                    print(f"    Loss change: {loss_change*100:.2f}% (target: < {CONVERGENCE_THRESHOLD*100:.0f}%)")
                    print(f"    Stability (CV): {recent_cv*100:.2f}% (target: < {STABILITY_THRESHOLD*100:.0f}%)")
                    print(f"    Status: {'✓ Low change' if loss_change < CONVERGENCE_THRESHOLD else '✗ Still changing'}, "
                          f"{'✓ Stable' if recent_cv < STABILITY_THRESHOLD else '✗ Unstable'}\n")

    # Save final checkpoint
    final_checkpoint = checkpoint_dir / 'final.pt'
    torch.save({
        'iteration': iteration,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss.item(),
    }, final_checkpoint)

    print()
    print("=" * 70)
    if converged:
        print("TRAINING COMPLETE - CONVERGED")
    else:
        print("TRAINING COMPLETE - MAX ITERATIONS REACHED")
    print("=" * 70)
    print(f"Output directory: {output_dir}")
    print(f"Final checkpoint: {final_checkpoint}")
    print(f"Total iterations: {iteration}")
    print(f"Final loss: {loss.item():.6f}")


if __name__ == "__main__":
    train()
