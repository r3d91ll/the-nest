#!/usr/bin/env python3
"""
BDH Philosophy Conversational POC v3 - Batch Size Test

HYPOTHESIS: batch_size=512 will eliminate volatility that plagued all batch_size=1 experiments.

Configuration:
- batch_size=512 (256 per GPU, dual A6000 with NVLink)
- 100K max iterations (adaptive stopping on convergence or grokking)
- LR=1e-4 (same as Run 1 - isolate batch size as only variable)
- Grokking detection: Sudden accuracy jumps (>10% in 500 iterations)
- Convergence detection: Stable loss (<0.2 volatility for 1000 iterations)
"""

import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

# Add BDH root to path
BDH_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(BDH_ROOT))

from bdh import BDH, BDHConfig
from src.utils import add_clean_start_argument, handle_clean_start, generate_experiment_readme

# ============================================================================
# Configuration
# ============================================================================

CONFIG = {
    "experiment": "BDH_Philosophy_Conversational_POC_v3",
    "version": "3.0",
    "hypothesis": "batch_size=512 eliminates volatility through gradient averaging, enabling stable training regardless of LR",
    
    # Model architecture - DEFAULT BDH (from paper/repo)
    "model": {
        "n_embd": 256,          # Default: 256 (not 1024)
        "n_layer": 6,           # Default: 6 (not 12)
        "n_head": 4,            # Default: 4 (not 8)
        "vocab_size": 256,
        "dropout": 0.1,
        "mlp_internal_dim_multiplier": 128  # Fixed in architecture
    },

    # Training configuration - KEY CHANGES
    "batch_size": 32,           # Testing safe batch size
    "block_size": 256,
    "learning_rate": 1e-4,      # Same as Run 1 (isolate batch_size as variable)
    "max_iters": 100000,        # Allow for long run / grokking discovery
    "device": "cuda:1",         # GPU1 only
    "use_data_parallel": False,  # Single GPU
    
    # Adaptive stopping - BDH-SPECIFIC CRITERIA
    "convergence_window": 2000,      # Check stability over 2K iterations (longer for Hebbian)
    "convergence_threshold": 0.15,   # Loss volatility <0.15 = converged (tighter)
    "grokking_window": 1000,         # Check for sudden jumps in 1K iters
    "grokking_threshold": 10.0,      # Accuracy jump >10% = grokking
    "hebbian_growth_threshold": 0.01, # Encoder/decoder norm growth <1% = saturated
    "min_iterations": 10000,         # Minimum iterations before allowing convergence (ensure Hebbian learning)
    
    # Logging
    "log_interval": 10,              # Log every 10 iterations (fast feedback)
    "checkpoint_interval": 1000,
    "keep_checkpoints": 5,
    
    # Dataset
    "dataset_path": "../../BDH_Philosophy_Conversational_POC/data/interleaved_15M.txt"
}

# ============================================================================
# Dataset Preparation
# ============================================================================

def load_dataset(path: str) -> torch.Tensor:
    """Load text dataset and convert to byte-level tokens."""
    print(f"\nLoading dataset: {path}")
    
    dataset_path = Path(path)
    if not dataset_path.exists():
        print(f"❌ Dataset not found: {path}")
        print(f"   Expected: {dataset_path.absolute()}")
        sys.exit(1)
    
    text = dataset_path.read_text(encoding='utf-8')
    print(f"✓ Loaded {len(text):,} characters")
    
    # Convert to byte-level tokens (0-255)
    data = torch.tensor([ord(c) % 256 for c in text], dtype=torch.long)
    print(f"✓ Encoded to {len(data):,} tokens")
    
    return data

def get_batch(data: torch.Tensor, batch_size: int, block_size: int, device: str):
    """Get random training batch."""
    # Random starting positions for each sample in batch
    ix = torch.randint(len(data) - block_size, (batch_size,))
    
    # Build batch
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    
    return x.to(device), y.to(device)

# ============================================================================
# Adaptive Stopping Detection
# ============================================================================

class StoppingDetector:
    """Detect convergence and grokking for adaptive stopping - BDH-AWARE."""

    def __init__(self, convergence_window=2000, convergence_threshold=0.15,
                 grokking_window=1000, grokking_threshold=10.0,
                 hebbian_growth_threshold=0.01, min_iterations=10000):
        self.convergence_window = convergence_window
        self.convergence_threshold = convergence_threshold
        self.grokking_window = grokking_window
        self.grokking_threshold = grokking_threshold
        self.hebbian_growth_threshold = hebbian_growth_threshold
        self.min_iterations = min_iterations

        self.loss_history = deque(maxlen=convergence_window)
        self.acc_history = deque(maxlen=grokking_window)
        self.encoder_norm_history = deque(maxlen=convergence_window)
        self.decoder_norm_history = deque(maxlen=convergence_window)
        self.iteration_count = 0

    def update(self, loss: float, accuracy: float, encoder_norm: float = None, decoder_norm: float = None):
        """Update history."""
        self.loss_history.append(loss)
        self.acc_history.append(accuracy)
        if encoder_norm is not None:
            self.encoder_norm_history.append(encoder_norm)
        if decoder_norm is not None:
            self.decoder_norm_history.append(decoder_norm)
        self.iteration_count += 1
    
    def check_convergence(self) -> tuple[bool, dict]:
        """
        Check if training has converged - BDH-SPECIFIC.

        For BDH, convergence means:
        1. Stable loss (low volatility)
        2. Hebbian norms have saturated (minimal growth)
        3. Minimum iterations met (ensure Hebbian learning occurred)
        """
        # Must meet minimum iteration requirement
        if self.iteration_count < self.min_iterations:
            return False, {"reason": f"Min iterations not met ({self.iteration_count}/{self.min_iterations})"}

        if len(self.loss_history) < self.convergence_window:
            return False, {"reason": "Insufficient history"}

        # Check loss stability
        losses = list(self.loss_history)
        loss_range = max(losses) - min(losses)
        loss_mean = np.mean(losses)
        loss_stable = loss_range < self.convergence_threshold

        # Check Hebbian norm saturation
        hebbian_saturated = False
        encoder_growth = 0.0
        decoder_growth = 0.0

        if len(self.encoder_norm_history) >= self.convergence_window:
            encoder_norms = list(self.encoder_norm_history)
            encoder_start = np.mean(encoder_norms[:100])
            encoder_end = np.mean(encoder_norms[-100:])
            encoder_growth = (encoder_end - encoder_start) / encoder_start if encoder_start > 0 else 0

            decoder_norms = list(self.decoder_norm_history)
            decoder_start = np.mean(decoder_norms[:100])
            decoder_end = np.mean(decoder_norms[-100:])
            decoder_growth = (decoder_end - decoder_start) / decoder_start if decoder_start > 0 else 0

            # Hebbian saturated if both encoder and decoder growth < threshold
            hebbian_saturated = (abs(encoder_growth) < self.hebbian_growth_threshold and
                                abs(decoder_growth) < self.hebbian_growth_threshold)

        # BDH convergence requires BOTH loss stability AND Hebbian saturation
        converged = loss_stable and hebbian_saturated

        return converged, {
            "loss_range": loss_range,
            "loss_mean": loss_mean,
            "loss_threshold": self.convergence_threshold,
            "loss_stable": loss_stable,
            "encoder_growth": encoder_growth,
            "decoder_growth": decoder_growth,
            "hebbian_threshold": self.hebbian_growth_threshold,
            "hebbian_saturated": hebbian_saturated,
            "iterations": self.iteration_count
        }
    
    def check_grokking(self) -> tuple[bool, dict]:
        """Check if grokking occurred (sudden accuracy jump)."""
        if len(self.acc_history) < self.grokking_window:
            return False, {}
        
        accs = list(self.acc_history)
        acc_start = np.mean(accs[:100])   # First 100 of window
        acc_end = np.mean(accs[-100:])    # Last 100 of window
        acc_jump = acc_end - acc_start
        
        grokked = acc_jump > self.grokking_threshold
        
        return grokked, {
            "acc_jump": acc_jump,
            "acc_start": acc_start,
            "acc_end": acc_end,
            "threshold": self.grokking_threshold
        }

# ============================================================================
# GPU Monitoring
# ============================================================================

def compute_hebbian_metrics(model) -> dict:
    """
    Compute Hebbian state metrics.
    Track encoder/decoder norms as proxy for synaptic strength.
    """
    metrics = {}

    with torch.no_grad():
        # Unwrap DataParallel if needed
        unwrapped_model = model.module if isinstance(model, nn.DataParallel) else model

        # Track encoder/decoder norms as proxy for synaptic strength
        encoder_norm = torch.norm(unwrapped_model.encoder).item()
        decoder_norm = torch.norm(unwrapped_model.decoder).item()
        encoder_v_norm = torch.norm(unwrapped_model.encoder_v).item()

        metrics["encoder_norm"] = encoder_norm
        metrics["decoder_norm"] = decoder_norm
        metrics["encoder_v_norm"] = encoder_v_norm

    return metrics

def get_gpu_stats():
    """Get GPU memory and temperature stats."""
    try:
        import subprocess
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.used,temperature.gpu,power.draw,utilization.gpu', 
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=2
        )
        
        stats = {}
        for idx, line in enumerate(result.stdout.strip().split('\n')):
            if idx < 2:  # GPU0 and GPU1
                parts = line.split(',')
                if len(parts) == 4:
                    stats[f'gpu{idx}_mem_used'] = int(parts[0].strip())
                    stats[f'gpu{idx}_temp'] = int(parts[1].strip())
                    stats[f'gpu{idx}_power'] = float(parts[2].strip())
                    stats[f'gpu{idx}_util'] = int(parts[3].strip())
        
        return stats
    except:
        return {}

# ============================================================================
# Training Loop
# ============================================================================

def train():
    """Main training loop with adaptive stopping."""
    
    # Parse arguments
    parser = add_clean_start_argument(argparse.ArgumentParser())
    args = parser.parse_args()
    
    # Setup output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(__file__).parent.parent / "runs" / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)
    
    handle_clean_start(output_dir, args.clean_start)
    
    print("=" * 80)
    print("BDH Philosophy Conversational POC v3 - BATCH SIZE TEST")
    print("=" * 80)
    print(f"\nHYPOTHESIS: batch_size=512 eliminates volatility")
    print(f"\nOutput: {output_dir}")
    print(f"Device: {CONFIG['device']}")
    print(f"Model: {CONFIG['model']['n_layer']} iter × {CONFIG['model']['n_embd']}D × {CONFIG['model']['n_head']} heads (DEFAULT BDH)")
    print(f"Batch: {CONFIG['batch_size']}")
    print(f"Max iterations: {CONFIG['max_iters']:,}")
    print(f"\nAdaptive Stopping:")
    print(f"  Convergence: Loss volatility <{CONFIG['convergence_threshold']} for {CONFIG['convergence_window']} iters")
    print(f"  Grokking: Accuracy jump >{CONFIG['grokking_threshold']}% in {CONFIG['grokking_window']} iters")
    print()
    
    # Save configuration
    config_file = output_dir / "config.json"
    with open(config_file, 'w') as f:
        json.dump(CONFIG, f, indent=2)
    print(f"✓ Saved config: {config_file}")
    
    # Load dataset
    data = load_dataset(CONFIG['dataset_path'])
    
    # Initialize model
    print("\nInitializing model...")
    model_config = BDHConfig(
        n_layer=CONFIG['model']['n_layer'],
        n_embd=CONFIG['model']['n_embd'],
        n_head=CONFIG['model']['n_head'],
        vocab_size=CONFIG['model']['vocab_size'],
        dropout=CONFIG['model']['dropout']
    )
    model = BDH(model_config)
    
    # Wrap in DataParallel for dual GPU
    if CONFIG['use_data_parallel'] and torch.cuda.device_count() >= 2:
        print(f"✓ Using DataParallel across {torch.cuda.device_count()} GPUs")
        model = nn.DataParallel(model, device_ids=[0, 1])
    
    model = model.to(CONFIG['device'])
    
    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"✓ Model: {n_params:,} parameters (~{n_params/1e6:.0f}M)")
    
    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG['learning_rate'])
    
    # Metrics file
    metrics_file = output_dir / "metrics.jsonl"
    
    # Checkpoints directory
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(exist_ok=True)
    
    # Stopping detector - BDH-AWARE
    detector = StoppingDetector(
        convergence_window=CONFIG['convergence_window'],
        convergence_threshold=CONFIG['convergence_threshold'],
        grokking_window=CONFIG['grokking_window'],
        grokking_threshold=CONFIG['grokking_threshold'],
        hebbian_growth_threshold=CONFIG['hebbian_growth_threshold'],
        min_iterations=CONFIG['min_iterations']
    )
    
    print(f"\n{'='*80}")
    print("Starting Training")
    print(f"{'='*80}\n")
    
    start_time = time.time()
    
    for iteration in range(CONFIG['max_iters']):
        iter_start = time.time()
        
        # Get batch
        x, y = get_batch(data, CONFIG['batch_size'], CONFIG['block_size'], CONFIG['device'])
        
        # Forward pass
        logits, loss = model(x, targets=y)
        
        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        
        # Gradient clipping
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        
        optimizer.step()
        
        iter_time = time.time() - iter_start
        
        # Compute metrics
        with torch.no_grad():
            preds = logits.argmax(dim=-1)
            accuracy = (preds == y).float().mean().item() * 100
            perplexity = torch.exp(loss).item()
        
        # Update stopping detector with Hebbian metrics
        with torch.no_grad():
            unwrapped_model = model.module if isinstance(model, nn.DataParallel) else model
            encoder_norm = torch.norm(unwrapped_model.encoder).item()
            decoder_norm = torch.norm(unwrapped_model.decoder).item()
        detector.update(loss.item(), accuracy, encoder_norm, decoder_norm)
        
        # Log metrics
        if (iteration + 1) % CONFIG['log_interval'] == 0 or iteration == 0:
            # Get GPU stats
            gpu_stats = get_gpu_stats()

            # Get Hebbian metrics
            hebbian_metrics = compute_hebbian_metrics(model)

            # Build metrics dict
            metrics = {
                "iteration": iteration + 1,
                "timestamp": time.time(),
                "train_loss": loss.item(),
                "train_accuracy": accuracy,
                "perplexity": perplexity,
                "grad_norm": grad_norm.item(),
                "iter_time_ms": iter_time * 1000,
                "learning_rate": CONFIG['learning_rate']
            }
            metrics.update(gpu_stats)
            metrics.update(hebbian_metrics)
            
            # Write to JSONL
            with open(metrics_file, 'a') as f:
                json.dump(metrics, f)
                f.write('\n')
            
            # Console output
            elapsed = time.time() - start_time
            eta = (elapsed / (iteration + 1)) * (CONFIG['max_iters'] - iteration - 1)
            
            print(f"Iter {iteration+1:6d}/{CONFIG['max_iters']} | "
                  f"Loss: {loss.item():.4f} | "
                  f"Acc: {accuracy:5.2f}% | "
                  f"Ppl: {perplexity:7.2f} | "
                  f"GradNorm: {grad_norm.item():.3f} | "
                  f"Time: {iter_time*1000:.1f}ms | "
                  f"ETA: {eta/3600:.1f}h")
        
        # Check stopping conditions every 100 iterations
        if (iteration + 1) % 100 == 0:
            converged, conv_info = detector.check_convergence()
            grokked, grok_info = detector.check_grokking()
            
            if converged:
                print(f"\n{'='*80}")
                print("✅ BDH CONVERGENCE DETECTED")
                print(f"{'='*80}")
                print(f"Loss stability:")
                print(f"  Range: {conv_info['loss_range']:.4f} (threshold: {conv_info['loss_threshold']:.2f}) - {'✅' if conv_info['loss_stable'] else '❌'}")
                print(f"  Mean: {conv_info['loss_mean']:.4f}")
                print(f"Hebbian saturation:")
                print(f"  Encoder growth: {conv_info['encoder_growth']*100:.2f}% (threshold: {conv_info['hebbian_threshold']*100:.1f}%)")
                print(f"  Decoder growth: {conv_info['decoder_growth']*100:.2f}% (threshold: {conv_info['hebbian_threshold']*100:.1f}%)")
                print(f"  Status: {'✅ SATURATED' if conv_info['hebbian_saturated'] else '❌ STILL GROWING'}")
                print(f"Iterations: {conv_info['iterations']:,} (min: {CONFIG['min_iterations']:,})")
                print(f"\nStopping at iteration {iteration+1}")
                break
            
            if grokked:
                print(f"\n{'='*80}")
                print("🔥 GROKKING DETECTED")
                print(f"{'='*80}")
                print(f"Accuracy jump: {grok_info['acc_jump']:.2f}% (threshold: {grok_info['threshold']}%)")
                print(f"Start: {grok_info['acc_start']:.2f}% → End: {grok_info['acc_end']:.2f}%")
                print(f"Over {CONFIG['grokking_window']} iterations")
                print(f"\nContinuing training to observe post-grokking behavior...")
                # Don't stop on grokking - keep training to see what happens
        
        # Checkpoint saving
        if (iteration + 1) % CONFIG['checkpoint_interval'] == 0:
            checkpoint_path = checkpoint_dir / f"checkpoint_iter_{iteration+1}.pt"
            
            # Handle DataParallel wrapping
            model_to_save = model.module if isinstance(model, nn.DataParallel) else model
            
            torch.save({
                'iteration': iteration + 1,
                'model_state_dict': model_to_save.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss.item(),
                'accuracy': accuracy,
                'config': CONFIG
            }, checkpoint_path)
            
            print(f"  ✓ Checkpoint saved: {checkpoint_path.name}")
            
            # Cleanup old checkpoints
            checkpoints = sorted(checkpoint_dir.glob("checkpoint_iter_*.pt"))
            if len(checkpoints) > CONFIG['keep_checkpoints']:
                for old_ckpt in checkpoints[:-CONFIG['keep_checkpoints']]:
                    old_ckpt.unlink()
    
    # Save final checkpoint
    final_checkpoint = checkpoint_dir / "checkpoint_final.pt"
    model_to_save = model.module if isinstance(model, nn.DataParallel) else model
    torch.save({
        'iteration': iteration + 1,
        'model_state_dict': model_to_save.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss.item(),
        'accuracy': accuracy,
        'config': CONFIG
    }, final_checkpoint)
    
    print(f"\n{'='*80}")
    print("Training Complete")
    print(f"{'='*80}")
    print(f"Total iterations: {iteration + 1:,}")
    print(f"Total time: {(time.time() - start_time)/3600:.2f} hours")
    print(f"Final loss: {loss.item():.4f}")
    print(f"Final accuracy: {accuracy:.2f}%")
    print(f"\nCheckpoint: {final_checkpoint}")
    print(f"Metrics: {metrics_file}")

if __name__ == "__main__":
    train()
