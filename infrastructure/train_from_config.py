#!/usr/bin/env python3
"""
Generic BDH Training Script - Runs training from a config.json file

This script is launched by the dashboard to run configured training runs.
It reads all parameters from config.json in the run directory.

Usage:
    python train_from_config.py --run-dir /path/to/experiment/runs/timestamp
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
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.bdh import BDH, BDHConfig


def load_data(config, project_root):
    """Load training data based on config."""
    data_config = config.get('data', {})
    dataset_path = data_config.get('dataset_path')

    if not dataset_path:
        raise ValueError("No dataset_path in config")

    dataset_path = Path(dataset_path)
    train_file = dataset_path / "train.txt"
    val_file = dataset_path / "val.txt"

    # Check if we have pre-split files
    if train_file.exists() and val_file.exists():
        print(f"Loading pre-split dataset from {dataset_path}")
        with open(train_file, 'r', encoding='utf-8') as f:
            train_text = f.read()
        with open(val_file, 'r', encoding='utf-8') as f:
            val_text = f.read()
    else:
        # Fallback: look for single file and split
        data_file = dataset_path / "input.txt"
        if not data_file.exists():
            # Try the path directly
            data_file = Path(dataset_path)

        if not data_file.exists():
            raise FileNotFoundError(f"Dataset not found: {dataset_path}")

        with open(data_file, 'r', encoding='utf-8') as f:
            text = f.read()

        train_split = data_config.get('train_split', 0.9)
        n = int(train_split * len(text))
        train_text = text[:n]
        val_text = text[n:]

    # Tokenization based on config
    tokenizer_config = config.get('tokenizer', {})
    method = tokenizer_config.get('method', 'byte')

    if method == 'byte':
        # Byte-level encoding
        train_data = torch.tensor([b for b in train_text.encode('utf-8')], dtype=torch.long)
        val_data = torch.tensor([b for b in val_text.encode('utf-8')], dtype=torch.long)
        print(f"Tokenization: byte-level (vocab=256)")
    else:
        # For BPE, we'd need a tokenizer - fallback to byte for now
        print(f"Warning: BPE tokenization not yet implemented, using byte-level")
        train_data = torch.tensor([b for b in train_text.encode('utf-8')], dtype=torch.long)
        val_data = torch.tensor([b for b in val_text.encode('utf-8')], dtype=torch.long)

    print(f"Train: {len(train_data):,} tokens | Val: {len(val_data):,} tokens")

    return train_data, val_data


def get_batch(data, batch_size, block_size, device):
    """Generate a random batch."""
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])
    return x.to(device), y.to(device)


@torch.no_grad()
def estimate_loss(model, train_data, val_data, batch_size, block_size, device):
    """Estimate loss on train and val sets."""
    model.eval()
    out = {}

    for split, data in [('train', train_data), ('val', val_data)]:
        losses = []
        for _ in range(50):  # 50 batches for estimation
            x, y = get_batch(data, batch_size, block_size, device)
            _, loss = model(x, targets=y)
            losses.append(loss.item())
        out[split] = sum(losses) / len(losses)

    model.train()
    return out


def get_gpu_stats(device):
    """Get GPU utilization stats."""
    if not torch.cuda.is_available():
        return {}

    try:
        gpu_id = device.index if device.type == 'cuda' else 0
        mem_used = torch.cuda.memory_allocated(device) / 1024**2  # MB
        mem_total = torch.cuda.get_device_properties(device).total_memory / 1024**2

        return {
            f'gpu{gpu_id}_mem_used': mem_used,
            f'gpu{gpu_id}_mem_total': mem_total,
        }
    except:
        return {}


def train(config, run_dir, device):
    """Main training loop."""

    # Extract config sections
    model_config = config.get('model', {})
    training_config = config.get('training', {})
    logging_config = config.get('logging', {})

    # Training params
    block_size = training_config.get('block_size', 512)
    batch_size = training_config.get('batch_size', 32)
    max_iters = training_config.get('max_iters', 3000)
    learning_rate = training_config.get('learning_rate', 1e-3)
    weight_decay = training_config.get('weight_decay', 0.1)

    # Logging params
    log_interval = logging_config.get('log_interval', 100)
    eval_interval = logging_config.get('eval_interval', 500)
    checkpoint_interval = logging_config.get('checkpoint_interval', 1000)

    # Load data
    train_data, val_data = load_data(config, PROJECT_ROOT)

    # Create model (note: block_size is a training param, not a model config param)
    bdh_config = BDHConfig(
        n_layer=model_config.get('n_layer', 6),
        n_embd=model_config.get('n_embd', 192),
        n_head=model_config.get('n_head', 4),
        mlp_internal_dim_multiplier=model_config.get('mlp_internal_dim_multiplier', 96),
        vocab_size=model_config.get('vocab_size', 256),
        dropout=model_config.get('dropout', 0.1),
    )
    model = BDH(bdh_config).to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: {n_params:,} parameters ({n_params/1e6:.1f}M)")

    # Optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay
    )

    # Compile if available
    if hasattr(torch, 'compile'):
        print("Compiling model with torch.compile...")
        model = torch.compile(model)

    # Enable TF32 for faster training
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    # Metrics file
    metrics_file = run_dir / "metrics.jsonl"

    # Update config with runtime info
    config['model']['total_params'] = n_params
    config['device'] = str(device)
    config['run_timestamp'] = run_dir.name
    config['status'] = 'running'

    with open(run_dir / "config.json", 'w') as f:
        json.dump(config, f, indent=2)

    # Training loop
    print(f"\nTraining for {max_iters} iterations...")
    print(f"Output: {run_dir}")
    print("-" * 60)

    start_time = time.time()

    for iteration in range(max_iters):
        # Get batch
        x, y = get_batch(train_data, batch_size, block_size, device)

        # Forward pass
        try:
            logits, loss, hebbian_stats = model(x, targets=y, return_hebbian_stats=True)
        except TypeError:
            # Fallback if model doesn't support hebbian stats
            logits, loss = model(x, targets=y)
            hebbian_stats = {}

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Logging
        if iteration % log_interval == 0:
            elapsed = time.time() - start_time

            metrics = {
                "iteration": iteration,
                "timestamp": time.time(),
                "loss": loss.item(),
                "elapsed_seconds": elapsed,
                "iter_time_ms": (elapsed / (iteration + 1)) * 1000 if iteration > 0 else 0,
            }

            # Add hebbian stats if available
            if hebbian_stats:
                metrics.update({
                    "x_activation_rate": hebbian_stats.get("x_activation_rate", 0),
                    "y_activation_rate": hebbian_stats.get("y_activation_rate", 0),
                    "xy_sparse_magnitude": hebbian_stats.get("xy_sparse_magnitude", 0),
                })

            # Add GPU stats
            metrics.update(get_gpu_stats(device))

            with open(metrics_file, 'a') as f:
                f.write(json.dumps(metrics) + '\n')

            print(f"iter {iteration:5d} | loss {loss.item():.4f} | "
                  f"elapsed {elapsed/60:.1f}m")

        # Evaluation
        if iteration % eval_interval == 0 and iteration > 0:
            losses = estimate_loss(model, train_data, val_data, batch_size, block_size, device)
            print(f"  eval | train_loss {losses['train']:.4f} | val_loss {losses['val']:.4f}")

            # Log eval metrics
            eval_metrics = {
                "iteration": iteration,
                "timestamp": time.time(),
                "train_loss": losses['train'],
                "val_loss": losses['val'],
                "is_eval": True
            }
            with open(metrics_file, 'a') as f:
                f.write(json.dumps(eval_metrics) + '\n')

        # Checkpoint
        if iteration % checkpoint_interval == 0 and iteration > 0:
            ckpt_path = run_dir / "checkpoints" / f"iter_{iteration:06d}.pt"
            ckpt_path.parent.mkdir(exist_ok=True)
            torch.save({
                'iteration': iteration,
                'model_state_dict': model.state_dict() if not hasattr(model, '_orig_mod') else model._orig_mod.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': config
            }, ckpt_path)
            print(f"  checkpoint saved: {ckpt_path.name}")

    # Final checkpoint
    final_ckpt = run_dir / "checkpoints" / "final.pt"
    final_ckpt.parent.mkdir(exist_ok=True)
    torch.save({
        'iteration': max_iters,
        'model_state_dict': model.state_dict() if not hasattr(model, '_orig_mod') else model._orig_mod.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': config
    }, final_ckpt)

    # Update config status
    config['status'] = 'completed'
    with open(run_dir / "config.json", 'w') as f:
        json.dump(config, f, indent=2)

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


def write_error_status(run_dir, error_type, error_message, suggestion=None):
    """Write error status to a file for the dashboard to read."""
    status = {
        "status": "error",
        "error_type": error_type,
        "error_message": error_message,
        "suggestion": suggestion,
        "timestamp": time.time()
    }
    with open(run_dir / "status.json", 'w') as f:
        json.dump(status, f, indent=2)


def main():
    parser = argparse.ArgumentParser(description="BDH Training from Config")
    parser.add_argument('--run-dir', type=str, required=True, help='Run directory with config.json')
    parser.add_argument('--device', type=str, default=None, help='Override device from config')
    args = parser.parse_args()

    run_dir = Path(args.run_dir)
    config_file = run_dir / "config.json"

    if not config_file.exists():
        print(f"Error: config.json not found in {run_dir}")
        sys.exit(1)

    with open(config_file) as f:
        config = json.load(f)

    # Device selection
    device_str = args.device or config.get('device', 'cuda:0')

    if torch.cuda.is_available() and 'cuda' in device_str:
        device = torch.device(device_str)
        gpu_name = torch.cuda.get_device_name(device)
        gpu_mem = torch.cuda.get_device_properties(device).total_memory / 1024**3
        print(f"Using GPU: {gpu_name} ({gpu_mem:.1f} GB)")
    else:
        device = torch.device('cpu')
        print("Using CPU")

    print(f"\n{'='*60}")
    print(f"Training: {config.get('experiment', {}).get('name', 'Unknown')}")
    print(f"Hypothesis: {config.get('experiment', {}).get('hypothesis', 'N/A')}")
    print(f"{'='*60}")

    # Train with error handling
    try:
        train(config, run_dir, device)
    except torch.cuda.OutOfMemoryError as e:
        error_msg = str(e)
        print(f"\n{'='*60}")
        print("ERROR: CUDA Out of Memory!")
        print(f"{'='*60}")
        print(f"\nThe model and batch configuration exceeded available GPU memory.")
        print(f"\nCurrent settings:")
        print(f"  - batch_size: {config.get('training', {}).get('batch_size', 'N/A')}")
        print(f"  - block_size: {config.get('training', {}).get('block_size', 'N/A')}")
        print(f"  - n_embd: {config.get('model', {}).get('n_embd', 'N/A')}")
        print(f"  - n_layer: {config.get('model', {}).get('n_layer', 'N/A')}")
        print(f"\nSuggestions to reduce memory usage:")
        print(f"  1. Reduce batch_size (try 16, 8, or 4)")
        print(f"  2. Reduce block_size (try 256 or 128)")
        print(f"  3. Reduce model size (n_embd, n_layer)")
        print(f"  4. Use a GPU with more VRAM")

        suggestion = (
            "Reduce batch_size (try 16, 8, or 4), reduce block_size (try 256 or 128), "
            "or reduce model size (n_embd, n_layer). Alternatively, use a GPU with more VRAM."
        )
        write_error_status(run_dir, "OOM", error_msg, suggestion)

        # Update config status
        config['status'] = 'error'
        config['error'] = 'CUDA Out of Memory'
        with open(run_dir / "config.json", 'w') as f:
            json.dump(config, f, indent=2)

        sys.exit(1)
    except Exception as e:
        import traceback
        error_msg = str(e)
        tb = traceback.format_exc()
        print(f"\n{'='*60}")
        print(f"ERROR: Training failed!")
        print(f"{'='*60}")
        print(tb)

        write_error_status(run_dir, "ERROR", error_msg, tb)

        # Update config status
        config['status'] = 'error'
        config['error'] = error_msg
        with open(run_dir / "config.json", 'w') as f:
            json.dump(config, f, indent=2)

        sys.exit(1)


if __name__ == "__main__":
    main()
