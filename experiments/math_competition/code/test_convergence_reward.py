"""
MATH Competition - Convergence Model WITH Reward Feedback

Test the fully-converged model (4700 iterations) WITH reward-modulated gradients.
Same model as baseline test, but now we apply online learning via reward feedback.

Research Question:
Can a fully-converged, traditionally-trained model benefit from reward feedback
during inference? Or does convergence rigidify the synapses too much?

Comparison:
- Baseline (no reward): Static evaluation (test_convergence_baseline.py)
- This test (with reward): Online learning with reward-modulated gradients

Model Details:
- Converged at step 4700 (early stopping)
- Best validation loss: 0.9027
- Same architecture as plastic/reward models (25.3M params)
"""

import os
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.models.bdh_instrumented import InstrumentedBDH, BDHConfig

# Force GPU 0 (same as training)
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = torch.device("cuda")
dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
ctx = torch.amp.autocast(device_type="cuda", dtype=ptdtype)
scaler = torch.amp.GradScaler(device="cuda", enabled=(dtype == "float16"))
torch.manual_seed(1337)

print(f"Using GPU 0 with dtype {dtype}")

# Configuration - MUST match training
BDH_CONFIG = BDHConfig(n_layer=6, n_embd=256, dropout=0.1, n_head=4, mlp_internal_dim_multiplier=128, vocab_size=256)
BLOCK_SIZE = 256
BATCH_SIZE = 32

# Test configuration
NUM_TEST_PROBLEMS = 10000
BATCHES_PER_CHECKPOINT = 10

# Reward-modulated gradient scaling
LEARNING_RATE = 1e-4  # Lower than training since model is converged
MIN_REWARD_SCALE = 0.1

# Paths
model_path = Path("experiments/math_competition/results_convergence/best_model.pt")
test_data_path = Path("training-datasets/MATH/train.txt")
output_dir = Path("experiments/math_competition/results_convergence_test_reward")
output_dir.mkdir(exist_ok=True)

print(f"\n=== Convergence Model Reward Test ===")
print(f"Model: {model_path}")
print(f"Test: Online learning with reward feedback")
print()

# Load model (fix PyTorch 2.6 weights_only issue)
print("Loading convergence model...")
checkpoint = torch.load(model_path, weights_only=False)
model = InstrumentedBDH(BDH_CONFIG).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.train()  # Enable gradient computation
print(f"✓ Loaded model from step {checkpoint['step']}")
print(f"✓ Validation loss at convergence: {checkpoint['val_loss']:.4f}")

# Optimizer for online learning
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.1)

# Load test data
print("\nLoading test data...")
data = np.memmap(str(test_data_path), dtype=np.uint8, mode="r")
test_data = data[int(0.9 * len(data)):]
print(f"✓ Loaded {len(test_data)} bytes of test data")

def get_sequential_batch(start_idx, batch_size=BATCH_SIZE):
    """Get sequential batch from test data"""
    max_start = len(test_data) - BLOCK_SIZE - 1
    indices = []
    for i in range(batch_size):
        idx = (start_idx + i * (BLOCK_SIZE + 1)) % max_start
        indices.append(idx)

    x = torch.stack([torch.from_numpy((test_data[i : i + BLOCK_SIZE]).astype(np.int64)) for i in indices])
    y = torch.stack([torch.from_numpy((test_data[i + 1 : i + 1 + BLOCK_SIZE]).astype(np.int64)) for i in indices])
    x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x, y

def calculate_accuracy(logits, targets):
    """Calculate token-level accuracy (our reward signal)"""
    preds = torch.argmax(logits, dim=-1)
    correct = (preds == targets).float()
    return correct.mean().item()

def modulate_gradients_by_reward(model, reward):
    """Scale gradients by reward signal - teaches model to respond to feedback"""
    scale = MIN_REWARD_SCALE + (1.0 - MIN_REWARD_SCALE) * reward
    for param in model.parameters():
        if param.grad is not None:
            param.grad *= scale

# Reward Test
print("\n=== Starting Reward Test (Online Learning) ===")
print(f"Processing {NUM_TEST_PROBLEMS // BATCH_SIZE} batches")
print(f"Learning rate: {LEARNING_RATE} (lower than training)")
print("Applying reward-modulated gradient updates")
print()

trajectory = []
batch_losses = []
batch_accuracies = []

num_batches = NUM_TEST_PROBLEMS // BATCH_SIZE

for batch_idx in tqdm(range(num_batches), desc="Reward-Modulated Learning"):
    start_idx = batch_idx * BATCH_SIZE * (BLOCK_SIZE + 1)
    x, y = get_sequential_batch(start_idx)

    with ctx:
        logits, loss = model(x, y)

    batch_loss = loss.item()
    batch_accuracy = calculate_accuracy(logits, y)

    batch_losses.append(batch_loss)
    batch_accuracies.append(batch_accuracy)

    # Online learning with reward-modulated gradients
    scaler.scale(loss).backward()
    modulate_gradients_by_reward(model, batch_accuracy)
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    if (batch_idx + 1) % BATCHES_PER_CHECKPOINT == 0:
        recent_losses = batch_losses[-BATCHES_PER_CHECKPOINT:]
        recent_accs = batch_accuracies[-BATCHES_PER_CHECKPOINT:]
        trajectory.append({
            'batch': batch_idx + 1,
            'problems_processed': (batch_idx + 1) * BATCH_SIZE,
            'current_loss': batch_loss,
            'current_accuracy': batch_accuracy,
            'avg_loss_last_10': np.mean(recent_losses),
            'avg_accuracy_last_10': np.mean(recent_accs),
        })

        print(f"\n--- Checkpoint at batch {batch_idx + 1} ({(batch_idx + 1) * BATCH_SIZE} problems) ---")
        print(f"Current loss: {batch_loss:.4f} | Accuracy: {batch_accuracy:.4f}")
        print(f"Avg (last 10): Loss {np.mean(recent_losses):.4f} | Acc {np.mean(recent_accs):.4f}")

# Analysis
print("\n=== Reward Test Complete ===")
print(f"Total batches: {len(batch_losses)}")
print(f"Total problems: {len(batch_losses) * BATCH_SIZE}")

early_losses = batch_losses[:len(batch_losses)//4]
late_losses = batch_losses[-len(batch_losses)//4:]
early_accs = batch_accuracies[:len(batch_accuracies)//4]
late_accs = batch_accuracies[-len(batch_accuracies)//4:]

print("\n=== Performance Analysis ===")
print(f"Overall average loss: {np.mean(batch_losses):.4f}")
print(f"Overall average accuracy: {np.mean(batch_accuracies):.4f}")
print(f"\nEarly (first 25%): Loss {np.mean(early_losses):.4f} | Acc {np.mean(early_accs):.4f}")
print(f"Late (last 25%):  Loss {np.mean(late_losses):.4f} | Acc {np.mean(late_accs):.4f}")
print(f"Change: Loss {np.mean(late_losses) - np.mean(early_losses):.4f} | Acc {np.mean(late_accs) - np.mean(early_accs):.4f}")

# Trend analysis
from sklearn.linear_model import LinearRegression
X_loss = np.arange(len(batch_losses)).reshape(-1, 1)
y_loss = np.array(batch_losses).reshape(-1, 1)
X_acc = np.arange(len(batch_accuracies)).reshape(-1, 1)
y_acc = np.array(batch_accuracies).reshape(-1, 1)

reg_loss = LinearRegression().fit(X_loss, y_loss)
reg_acc = LinearRegression().fit(X_acc, y_acc)
slope_loss = reg_loss.coef_[0][0]
slope_acc = reg_acc.coef_[0][0]

print(f"\nTrend: Loss slope = {slope_loss:.6f} | Acc slope = {slope_acc:.6f}")

# Save results
print(f"\n✓ Saving results to {output_dir}/")
with open(output_dir / "batch_losses.json", "w") as f:
    json.dump(batch_losses, f)
with open(output_dir / "batch_accuracies.json", "w") as f:
    json.dump(batch_accuracies, f)
with open(output_dir / "trajectory.json", "w") as f:
    json.dump(trajectory, f, indent=2)

summary = {
    'model': 'convergence_4700_steps',
    'test_type': 'reward_modulated',
    'total_batches': len(batch_losses),
    'total_problems': len(batch_losses) * BATCH_SIZE,
    'overall_avg_loss': float(np.mean(batch_losses)),
    'overall_avg_accuracy': float(np.mean(batch_accuracies)),
    'early_avg_loss': float(np.mean(early_losses)),
    'early_avg_accuracy': float(np.mean(early_accs)),
    'late_avg_loss': float(np.mean(late_losses)),
    'late_avg_accuracy': float(np.mean(late_accs)),
    'loss_slope': float(slope_loss),
    'accuracy_slope': float(slope_acc),
}

with open(output_dir / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)

print(f"\n=== Convergence Model Reward Test Summary ===")
print(f"Final accuracy: {summary['overall_avg_accuracy']*100:.1f}%")
print(f"Improvement (early→late): {(summary['late_avg_accuracy'] - summary['early_avg_accuracy'])*100:.1f}%")
print(f"Trend: {'Improving' if slope_acc > 0 else 'Stable/Declining'}")

print(f"\n=== Research Question: Can Converged Models Adapt? ===")
if slope_acc > 0.0001:
    print("✓ YES - Converged model CAN benefit from reward feedback")
    print("  Synapses retained plasticity despite full convergence")
else:
    print("✗ NO - Converged model shows minimal/no improvement")
    print("  Convergence may rigidify synapses, reducing adaptability")

print(f"\n=== Next: Compare All Models ===")
print("Experimental matrix complete:")
print(f"  1K Plastic (no reward):     ~45% accuracy, flat trajectory")
print(f"  1K Reward:                  73.1% accuracy, strong improvement")
print(f"  2K Plastic (no reward):     pending...")
print(f"  Convergence (no reward):    pending... (baseline test running)")
print(f"  Convergence (with reward):  {summary['overall_avg_accuracy']*100:.1f}% accuracy")
print()
print("Run comprehensive comparison:")
print("  python experiments/math_competition/code/compare_all_models.py")
