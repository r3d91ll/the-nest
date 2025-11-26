#!/usr/bin/env python3
"""
BDH Classic Training - 10M Parameter Reference Experiment

Mirrors the original pathwaycom/bdh training setup with byte-level encoding.

Usage:
    python train.py [--clean-start]
"""

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.bdh import BDH, BDHConfig


# =============================================================================
# Configuration
# =============================================================================

CONFIG = {
    # Experiment
    "experiment": "bdh_classic_10m",
    "version": "1.0",
    "hypothesis": "BDH with byte-level encoding learns Shakespeare character patterns",

    # Model - ~10.7M parameters
    "model": {
        "n_layer": 6,
        "n_embd": 192,
        "n_head": 4,
        "mlp_internal_dim_multiplier": 96,
        "vocab_size": 256,  # Byte-level
        "dropout": 0.1
    },

    # Training (mirrors pathwaycom/bdh)
    "block_size": 512,
    "batch_size": 32,
    "max_iters": 3000,
    "learning_rate": 1e-3,
    "weight_decay": 0.1,

    # Logging
    "log_interval": 100,
    "eval_interval": 500,
    "checkpoint_interval": 1000,

    # Data
    "data_path": "training-datasets/shakespeare/input.txt",
    "train_split": 0.9
}


# =============================================================================
# Data Loading
# =============================================================================

def load_data(config):
    """Load and split Shakespeare dataset."""
    data_path = PROJECT_ROOT / config["data_path"]

    if not data_path.exists():
        raise FileNotFoundError(f"Dataset not found: {data_path}")

    with open(data_path, 'r', encoding='utf-8') as f:
        text = f.read()

    # Byte-level encoding
    data = torch.tensor([b for b in text.encode('utf-8')], dtype=torch.long)

    # Split
    n = int(config["train_split"] * len(data))
    train_data = data[:n]
    val_data = data[n:]

    print(f"Dataset: {len(text):,} chars -> {len(data):,} bytes")
    print(f"Train: {len(train_data):,} | Val: {len(val_data):,}")

    return train_data, val_data


def get_batch(data, batch_size, block_size, device):
    """Generate a random batch."""
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)


# =============================================================================
# Training
# =============================================================================

@torch.no_grad()
def estimate_loss(model, train_data, val_data, config, device):
    """Estimate loss on train and val sets."""
    model.eval()
    out = {}

    for split, data in [('train', train_data), ('val', val_data)]:
        losses = []
        for _ in range(50):  # 50 batches for estimation
            x, y = get_batch(data, config["batch_size"], config["block_size"], device)
            _, loss = model(x, targets=y)
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)

    model.train()
    return out


def train(config, output_dir, device):
    """Main training loop."""

    # Load data
    train_data, val_data = load_data(config)

    # Create model
    model_config = BDHConfig(**config["model"])
    model = BDH(model_config).to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: {n_params:,} parameters ({n_params/1e6:.1f}M)")

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["learning_rate"],
        weight_decay=config["weight_decay"]
    )

    # Compile if available
    if hasattr(torch, 'compile'):
        print("Compiling model with torch.compile...")
        model = torch.compile(model)

    # Enable TF32 for faster training
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Metrics file
    metrics_file = output_dir / "metrics.jsonl"

    # Save config
    config["model"]["total_params"] = n_params
    config["device"] = str(device)
    config["run_timestamp"] = output_dir.name

    with open(output_dir / "config.json", 'w') as f:
        json.dump(config, f, indent=2)

    # Training loop
    print(f"\nTraining for {config['max_iters']} iterations...")
    print(f"Output: {output_dir}")
    print("-" * 60)

    start_time = time.time()

    for iteration in range(config["max_iters"]):
        # Get batch
        x, y = get_batch(train_data, config["batch_size"], config["block_size"], device)

        # Forward pass with Hebbian stats
        logits, loss, hebbian_stats = model(x, targets=y, return_hebbian_stats=True)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Logging
        if iteration % config["log_interval"] == 0:
            elapsed = time.time() - start_time

            metrics = {
                "iteration": iteration,
                "timestamp": time.time(),
                "loss": loss.item(),
                "x_activation_rate": hebbian_stats["x_activation_rate"],
                "y_activation_rate": hebbian_stats["y_activation_rate"],
                "xy_sparse_magnitude": hebbian_stats["xy_sparse_magnitude"],
                "elapsed_seconds": elapsed
            }

            with open(metrics_file, 'a') as f:
                f.write(json.dumps(metrics) + '\n')

            print(f"iter {iteration:5d} | loss {loss.item():.4f} | "
                  f"x_act {hebbian_stats['x_activation_rate']:.3f} | "
                  f"y_act {hebbian_stats['y_activation_rate']:.3f}")

        # Evaluation
        if iteration % config["eval_interval"] == 0 and iteration > 0:
            losses = estimate_loss(model, train_data, val_data, config, device)
            print(f"  eval | train_loss {losses['train']:.4f} | val_loss {losses['val']:.4f}")

        # Checkpoint
        if iteration % config["checkpoint_interval"] == 0 and iteration > 0:
            ckpt_path = output_dir / "checkpoints" / f"iter_{iteration:06d}.pt"
            ckpt_path.parent.mkdir(exist_ok=True)
            torch.save({
                'iteration': iteration,
                'model_state_dict': model.state_dict() if not hasattr(model, '_orig_mod') else model._orig_mod.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config
            }, ckpt_path)
            print(f"  checkpoint saved: {ckpt_path.name}")

    # Final checkpoint
    final_ckpt = output_dir / "checkpoints" / "final.pt"
    final_ckpt.parent.mkdir(exist_ok=True)
    torch.save({
        'iteration': config["max_iters"],
        'model_state_dict': model.state_dict() if not hasattr(model, '_orig_mod') else model._orig_mod.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config
    }, final_ckpt)

    total_time = time.time() - start_time
    print("-" * 60)
    print(f"Training complete! Total time: {total_time/60:.1f} minutes")
    print(f"Final checkpoint: {final_ckpt}")

    # Sample generation
    print("\n--- Sample Generation ---")
    model.eval()

    # Start with a newline
    prompt = torch.tensor([[ord('\n')]], dtype=torch.long, device=device)

    with torch.no_grad():
        generated = model.generate(prompt, max_new_tokens=200, temperature=0.8, top_k=40)

    # Decode bytes back to text
    generated_bytes = bytes(generated[0].tolist())
    try:
        generated_text = generated_bytes.decode('utf-8', errors='replace')
        print(generated_text)
    except:
        print("[Could not decode output]")


def main():
    parser = argparse.ArgumentParser(description="BDH Classic Training")
    parser.add_argument('--clean-start', action='store_true', help='Remove previous runs')
    parser.add_argument('--device', type=str, default='cuda:0', help='Device to use')
    args = parser.parse_args()

    # Setup output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(__file__).parent.parent / "runs" / timestamp

    if args.clean_start:
        runs_dir = Path(__file__).parent.parent / "runs"
        if runs_dir.exists():
            import shutil
            shutil.rmtree(runs_dir)
            print(f"Cleaned: {runs_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)

    # Device
    if torch.cuda.is_available() and 'cuda' in args.device:
        device = torch.device(args.device)
        print(f"Using GPU: {torch.cuda.get_device_name(device)}")
    else:
        device = torch.device('cpu')
        print("Using CPU")

    # Train
    train(CONFIG, output_dir, device)


if __name__ == "__main__":
    main()
