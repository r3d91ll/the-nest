"""
MATH Competition - Convergence Training (GPU0)

Train BDH to FULL CONVERGENCE on MATH dataset.
Tests traditional static learning approach.

Experiment Design:
- Train until validation loss plateaus (early stopping)
- Max 10,000 iterations with patience=200
- Creates fully converged, rigid model
- Test with static evaluation (no online learning)

Comparison:
- This model: Converged → rigid synapses → static performance
- Plastic model (GPU1): Partial training → adaptive synapses → online learning

Hypothesis to test: Does maintaining plasticity beat full convergence?
"""

import os
import json
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import torch
import torch.nn as nn

from src.models.bdh_instrumented import InstrumentedBDH, BDHConfig

# Force GPU 0
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device("cuda")
dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
ctx = torch.amp.autocast(device_type="cuda", dtype=ptdtype)
scaler = torch.amp.GradScaler(device="cuda", enabled=(dtype == "float16"))
torch.manual_seed(1337)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

print(f"Using GPU 0 with dtype {dtype}")

# Configuration - CONVERGENCE TRAINING
BDH_CONFIG = BDHConfig(n_layer=6, n_embd=256, dropout=0.1, n_head=4, mlp_internal_dim_multiplier=128, vocab_size=256)
BLOCK_SIZE = 256
BATCH_SIZE = 32
MAX_ITERS = 10000
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.1
LOG_FREQ = 50
EVAL_FREQ = 100
CHECKPOINT_FREQ = 1000

# Early stopping parameters
PATIENCE = 30  # Stop if no improvement for 30 evals (3000 iterations)
BEST_VAL_LOSS = float('inf')
PATIENCE_COUNTER = 0

# MATH DATASET PATHS
input_file_path = Path("training-datasets/MATH/train.txt")
output_dir = Path("experiments/math_competition/results_convergence")
output_dir.mkdir(exist_ok=True)

def get_batch(split):
    data = np.memmap(str(input_file_path), dtype=np.uint8, mode="r")
    if split == "train":
        data = data[: int(0.9 * len(data))]
    else:
        data = data[int(0.9 * len(data)) :]
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([torch.from_numpy((data[i : i + BLOCK_SIZE]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i + 1 : i + 1 + BLOCK_SIZE]).astype(np.int64)) for i in ix])
    x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x, y

@torch.no_grad()
def evaluate_loss():
    """Evaluate validation loss"""
    model.eval()
    losses = []
    for _ in range(10):  # Average over 10 batches
        x, y = get_batch("val")
        with ctx:
            logits, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return np.mean(losses)

# Initialize model
print("\nInitializing BDH model...")
print(f"Config: {BDH_CONFIG}")
model = InstrumentedBDH(BDH_CONFIG).to(device)
print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

# Optimizer
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

# Measure initial sparsity
print("\n=== Initial Sparsity (Untrained) ===")
model.eval()
x, y = get_batch("val")
model.enable_capture()
with torch.no_grad():
    logits, loss = model(x, y)
initial_sparsity = model.get_sparsity_stats()
print(json.dumps(initial_sparsity, indent=2))
model.disable_capture()

# Training
print(f"\n=== Starting CONVERGENCE Training (max {MAX_ITERS} iterations) ===")
print("Training to full convergence with early stopping (patience=200)")
print("Goal: Create rigid, fully-converged model for comparison")
print()

model.train()
training_history = []

for iter_num in range(MAX_ITERS):
    x, y = get_batch("train")

    with ctx:
        logits, loss = model(x, y)

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    if (iter_num + 1) % LOG_FREQ == 0:
        print(f"Step: {iter_num + 1}/{MAX_ITERS} | Loss: {loss.item():.4f}")

    if (iter_num + 1) % EVAL_FREQ == 0:
        val_loss = evaluate_loss()
        training_history.append({
            'step': iter_num + 1,
            'train_loss': loss.item(),
            'val_loss': val_loss
        })

        print(f"\n--- Eval at step {iter_num + 1} ---")
        print(f"Val Loss: {val_loss:.4f} | Best: {BEST_VAL_LOSS:.4f}")

        # Early stopping check
        if val_loss < BEST_VAL_LOSS:
            BEST_VAL_LOSS = val_loss
            PATIENCE_COUNTER = 0
            # Save best model
            torch.save({
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "step": iter_num + 1,
                "val_loss": val_loss
            }, output_dir / "best_model.pt")
            print(f"✓ New best model saved (val_loss: {val_loss:.4f})")
        else:
            PATIENCE_COUNTER += 1
            print(f"No improvement ({PATIENCE_COUNTER}/{PATIENCE})")

        if PATIENCE_COUNTER >= PATIENCE:
            print(f"\n=== Early Stopping at step {iter_num + 1} ===")
            print(f"No improvement for {PATIENCE} evaluations")
            print(f"Best val loss: {BEST_VAL_LOSS:.4f}")
            break

    if (iter_num + 1) % CHECKPOINT_FREQ == 0:
        print(f"\n--- Saving checkpoint at step {iter_num + 1} ---")
        checkpoint_dir = output_dir / f"checkpoint_{iter_num + 1}"
        checkpoint_dir.mkdir(exist_ok=True)
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": iter_num + 1
        }, checkpoint_dir / "model.pt")
        synapses = model.get_synapse_matrices()
        np.savez(checkpoint_dir / "synapses.npz", **synapses)
        print(f"Checkpoint saved to {checkpoint_dir}")

# Final measurements
print("\n=== Training Complete ===")
print(f"Converged at step {iter_num + 1}")
print(f"Best validation loss: {BEST_VAL_LOSS:.4f}")

# Load best model
print("\nLoading best model for final measurements...")
checkpoint = torch.load(output_dir / "best_model.pt")
model.load_state_dict(checkpoint['model_state_dict'])

print("Measuring final sparsity...")
model.eval()
x, y = get_batch("val")
model.enable_capture()
with torch.no_grad():
    logits, loss = model(x, y)
final_sparsity = model.get_sparsity_stats()
print(json.dumps(final_sparsity, indent=2))

# Save results
print(f"\n✓ All results saved to {output_dir}/")
synapses = model.get_synapse_matrices()
np.savez(output_dir / "final_synapses.npz", **synapses)
with open(output_dir / "initial_sparsity.json", "w") as f:
    json.dump(initial_sparsity, f, indent=2)
with open(output_dir / "final_sparsity.json", "w") as f:
    json.dump(final_sparsity, f, indent=2)
with open(output_dir / "training_history.json", "w") as f:
    json.dump(training_history, f, indent=2)

print("\nNext: Test converged model with static evaluation")
print("  python experiments/math_competition/code/test_convergence.py")
