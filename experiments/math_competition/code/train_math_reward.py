"""
MATH Competition - Reward-Modulated Plasticity Training (GPU1)

Train BDH with REWARD-MODULATED Hebbian learning.
Tests if reward feedback during training creates better plasticity.

Experiment Design:
- Train for 1000 iterations (same as plastic model)
- Modulate learning based on reward signal (accuracy)
- Reward signal: +1 for correct prediction, -1 for incorrect
- Scale gradients by reward to reinforce Hebbian plasticity
- Hypothesis: Reward-guided training → better online learning

Comparison:
- Plastic model (train_math.py): Pure gradient descent
- This model: Reward-modulated gradient descent
- Test both with Option 2 to see which responds better to reward feedback
"""

import os
import json
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import torch
import torch.nn as nn

from src.models.bdh_instrumented import InstrumentedBDH, BDHConfig

# Force GPU 1
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
device = torch.device("cuda")
dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
ctx = torch.amp.autocast(device_type="cuda", dtype=ptdtype)
scaler = torch.amp.GradScaler(device="cuda", enabled=(dtype == "float16"))
torch.manual_seed(1337)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

print(f"Using GPU 1 with dtype {dtype}")

# Configuration - REWARD-MODULATED TRAINING
BDH_CONFIG = BDHConfig(n_layer=6, n_embd=256, dropout=0.1, n_head=4, mlp_internal_dim_multiplier=128, vocab_size=256)
BLOCK_SIZE = 256
BATCH_SIZE = 32
MAX_ITERS = 1000  # Same as plastic model
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.1
LOG_FREQ = 50
EVAL_FREQ = 100
CHECKPOINT_FREQ = 200

# Reward modulation parameters
REWARD_SCALE = 0.5  # How much to scale gradients by reward
MIN_REWARD_SCALE = 0.1  # Minimum scaling (even for wrong predictions)

# MATH DATASET PATHS
input_file_path = Path("training-datasets/MATH/train.txt")
output_dir = Path("experiments/math_competition/results_reward")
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
    if torch.cuda.is_available():
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x, y

def calculate_reward(logits, targets):
    """
    Calculate reward signal based on prediction accuracy.
    Returns: reward in [0, 1] where 1 = perfect, 0 = worst
    """
    # Get predictions
    preds = torch.argmax(logits, dim=-1)
    # Calculate accuracy per sample
    correct = (preds == targets).float()
    # Average across sequence dimension for each sample
    accuracy_per_sample = correct.mean(dim=1)  # [batch_size]
    # Return average accuracy across batch as reward
    return accuracy_per_sample.mean().item()

def modulate_gradients_by_reward(model, reward):
    """
    Scale gradients by reward signal.
    High reward → larger updates (reinforce)
    Low reward → smaller updates (discourage)
    """
    # Scale: reward in [0,1], we map to [MIN_REWARD_SCALE, 1.0]
    scale = MIN_REWARD_SCALE + (1.0 - MIN_REWARD_SCALE) * reward

    for param in model.parameters():
        if param.grad is not None:
            param.grad *= scale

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
print(f"\n=== Starting REWARD-MODULATED Training ({MAX_ITERS} iterations) ===")
print("Training with reward-modulated gradient scaling")
print("Hypothesis: Reward signals during training create better plasticity")
print("Goal: Model learns to respond to reward feedback for online learning")
print()

model.train()
reward_history = []

for iter_num in range(MAX_ITERS):
    x, y = get_batch("train")

    # Forward pass
    with ctx:
        logits, loss = model(x, y)

    # Calculate reward signal (accuracy)
    with torch.no_grad():
        reward = calculate_reward(logits, y)
    reward_history.append(reward)

    # Backward pass
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)

    # REWARD MODULATION: Scale gradients by reward signal
    modulate_gradients_by_reward(model, reward)

    # Gradient clipping (after reward modulation)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

    # Optimizer step
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    if (iter_num + 1) % LOG_FREQ == 0:
        recent_reward = np.mean(reward_history[-LOG_FREQ:])
        print(f"Step: {iter_num + 1}/{MAX_ITERS} | Loss: {loss.item():.4f} | Reward: {recent_reward:.4f}")

    if (iter_num + 1) % EVAL_FREQ == 0:
        print(f"\n--- Measuring sparsity at step {iter_num + 1} ---")
        model.eval()
        x_val, y_val = get_batch("val")
        model.enable_capture()
        with torch.no_grad():
            logits, loss_val = model(x_val, y_val)
            val_reward = calculate_reward(logits, y_val)
        stats = model.get_sparsity_stats()
        print(f"Val Loss: {loss_val.item():.4f} | Val Reward: {val_reward:.4f}")
        print(f"Overall sparsity: {stats['overall_sparsity']:.3f}")
        print(f"Layer 0 sparsity: {stats['layer_0_sparsity']:.3f}")
        print(f"Layer 1 sparsity: {stats['layer_1_sparsity']:.3f}")
        print(f"Layer 2 sparsity: {stats['layer_2_sparsity']:.3f}")
        print(f"Layer 3 sparsity: {stats['layer_3_sparsity']:.3f}")
        print(f"Layer 4 sparsity: {stats['layer_4_sparsity']:.3f}")
        print(f"Layer 5 sparsity: {stats['layer_5_sparsity']:.3f}")
        sample_text = ''.join([chr(int(c)) if 0 <= int(c) < 128 else '?' for c in x_val[0, :50].cpu().numpy()])
        print(f"Sample: {sample_text[:80]}...")
        model.disable_capture()
        model.train()

    if (iter_num + 1) % CHECKPOINT_FREQ == 0:
        print(f"\n--- Saving checkpoint at step {iter_num + 1} ---")
        checkpoint_dir = output_dir / f"checkpoint_{iter_num + 1}"
        checkpoint_dir.mkdir(exist_ok=True)
        torch.save({
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "step": iter_num + 1,
            "reward_history": reward_history,
        }, checkpoint_dir / "model.pt")
        synapses = model.get_synapse_matrices()
        np.savez(checkpoint_dir / "synapses.npz", **synapses)
        print(f"Checkpoint saved to {checkpoint_dir}")

# Final measurements
print("\n=== Training Complete ===")
print("Measuring final sparsity...")
model.eval()
x, y = get_batch("val")
model.enable_capture()
with torch.no_grad():
    logits, loss = model(x, y)
    final_reward = calculate_reward(logits, y)
final_sparsity = model.get_sparsity_stats()
print(json.dumps(final_sparsity, indent=2))
print(f"Final reward: {final_reward:.4f}")

# Final generation sample
print("\n=== Final Generation Sample ===")
sample_len = 256
context = x[0, :1].unsqueeze(0)
generated = []
for _ in range(sample_len):
    with torch.no_grad():
        logits, _ = model(context, None)
        next_token = torch.argmax(logits[0, -1, :]).unsqueeze(0).unsqueeze(0)
        generated.append(int(next_token.item()))
        context = torch.cat([context, next_token], dim=1)[:, -BLOCK_SIZE:]
sample_text = ''.join([chr(c) if 0 <= c < 128 else '?' for c in generated])
print(sample_text)

# Save final results
print(f"\n✓ All results saved to {output_dir}/")
torch.save({
    "model_state_dict": model.state_dict(),
    "step": MAX_ITERS,
    "reward_history": reward_history,
}, output_dir / "final_model.pt")
synapses = model.get_synapse_matrices()
np.savez(output_dir / "final_synapses.npz", **synapses)

with open(output_dir / "initial_sparsity.json", "w") as f:
    json.dump(initial_sparsity, f, indent=2)
with open(output_dir / "final_sparsity.json", "w") as f:
    json.dump(final_sparsity, f, indent=2)
with open(output_dir / "reward_history.json", "w") as f:
    json.dump(reward_history, f)

print("  - initial_sparsity.json")
print("  - final_sparsity.json")
print("  - final_model.pt")
print("  - final_synapses.npz")
print("  - reward_history.json")
print(f"  - checkpoints at steps {', '.join([str(i) for i in range(CHECKPOINT_FREQ, MAX_ITERS+1, CHECKPOINT_FREQ)])}")

# Reward analysis
print("\n=== Reward Analysis ===")
early_reward = np.mean(reward_history[:len(reward_history)//4])
late_reward = np.mean(reward_history[-len(reward_history)//4:])
print(f"Early training reward (first 25%): {early_reward:.4f}")
print(f"Late training reward (last 25%): {late_reward:.4f}")
print(f"Improvement: {late_reward - early_reward:.4f}")
print(f"Final average reward: {np.mean(reward_history):.4f}")

print("\nNext: Test reward-modulated model with Option 2")
print("  python experiments/math_competition/code/test_reward_modulated.py")
