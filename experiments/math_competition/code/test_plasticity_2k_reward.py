"""
MATH Competition - 2K Plastic Model WITH Reward Feedback

Test the 2K-trained plastic model WITH reward-modulated gradients during inference.
This completes the experimental matrix to determine if 2K training provides
sufficient foundation for effective reward fine-tuning.

Research Question:
Does 2K training establish strong enough foundation for reward fine-tuning,
or is full convergence (4.7K) necessary for optimal results?

Expected Performance:
- Hypothesis: 82-83% (between 1K+reward at 73.1% and Convergence+reward at 84.3%)
- This tests if foundation quality (2K: 74% vs Convergence: 74% vs 1K: 45%) matters

Comparison:
- 1K + Reward: 73.1% → 74.6% (weak foundation, modest gains)
- 2K + Reward: ??? → ??? (THIS TEST)
- Convergence + Reward: 76.1% → 84.3% (strong foundation, best gains)

Model Details:
- Trained for 2000 iterations
- Final validation accuracy: 73.4%
- Baseline (no reward) performance: 74.2%
"""

import os
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.models.bdh_instrumented import InstrumentedBDH, BDHConfig

# Force GPU 1 (same as 2K training)
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
device = torch.device("cuda")
dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
ctx = torch.amp.autocast(device_type="cuda", dtype=ptdtype)
scaler = torch.amp.GradScaler(device="cuda", enabled=(dtype == "float16"))
torch.manual_seed(1337)

print(f"Using GPU 1 with dtype {dtype}")

# Configuration - MUST match training
BDH_CONFIG = BDHConfig(n_layer=6, n_embd=256, dropout=0.1, n_head=4, mlp_internal_dim_multiplier=128, vocab_size=256)
BLOCK_SIZE = 256
BATCH_SIZE = 32

# Test configuration
NUM_TEST_PROBLEMS = 10000
BATCHES_PER_CHECKPOINT = 10

# Reward-modulated gradient scaling
LEARNING_RATE = 1e-4  # Lower than training for fine-tuning
MIN_REWARD_SCALE = 0.1

# Paths
model_path = Path("experiments/math_competition/results_plastic_2k/final_model.pt")
test_data_path = Path("training-datasets/MATH/train.txt")
output_dir = Path("experiments/math_competition/results_plastic_2k_test_reward")
output_dir.mkdir(exist_ok=True)

print(f"\n=== 2K Plastic Model + Reward Fine-Tuning ===")
print(f"Model: {model_path}")
print(f"Test: Online learning with reward feedback")
print(f"Goal: Complete experimental matrix")
print()

# Load model (fix PyTorch 2.6 weights_only issue)
print("Loading 2K plastic model...")
checkpoint = torch.load(model_path, weights_only=False)
model = InstrumentedBDH(BDH_CONFIG).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.train()  # Enable gradient computation
print(f"✓ Loaded model from step {checkpoint['step']}")
print(f"✓ Baseline (no reward) performance: 74.2%")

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
print("\n=== Starting Reward Fine-Tuning (Online Learning) ===")
print(f"Processing {NUM_TEST_PROBLEMS // BATCH_SIZE} batches")
print(f"Learning rate: {LEARNING_RATE}")
print("Applying reward-modulated gradient updates")
print()

trajectory = []
batch_losses = []
batch_accuracies = []

num_batches = NUM_TEST_PROBLEMS // BATCH_SIZE

for batch_idx in tqdm(range(num_batches), desc="Reward Fine-Tuning"):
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
print("\n=== Reward Fine-Tuning Complete ===")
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
    'model': 'plastic_2k_2000_steps',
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

print(f"\n=== 2K Plastic + Reward Summary ===")
print(f"Final accuracy: {summary['overall_avg_accuracy']*100:.1f}%")
print(f"Improvement (early→late): {(summary['late_avg_accuracy'] - summary['early_avg_accuracy'])*100:.1f}%")
print(f"Trend: {'Improving' if slope_acc > 0 else 'Stable/Declining'}")

print(f"\n=== Complete Experimental Matrix ===")
print("Foundation Quality vs. Reward Fine-Tuning Effectiveness:")
print(f"  1K Plastic (45% base) + Reward:     73.1% → 74.6% (gain: +1.5%)")
print(f"  2K Plastic (74% base) + Reward:     {summary['early_avg_accuracy']*100:.1f}% → {summary['late_avg_accuracy']*100:.1f}% (gain: {(summary['late_avg_accuracy'] - summary['early_avg_accuracy'])*100:.1f}%)")
print(f"  Convergence (74% base) + Reward:    76.1% → 84.3% (gain: +8.2%)")
print()

print(f"\n=== Research Question Answered ===")
if summary['late_avg_accuracy'] > 0.820:
    print("✓ 2K training provides NEARLY SUFFICIENT foundation for reward fine-tuning")
    print(f"  {summary['late_avg_accuracy']*100:.1f}% approaches convergence+reward (84.3%)")
    print("  → 2K training may be more efficient than full convergence")
elif summary['late_avg_accuracy'] > 0.780:
    print("⚠ 2K training provides PARTIAL foundation for reward fine-tuning")
    print(f"  {summary['late_avg_accuracy']*100:.1f}% is between 1K+reward (74.6%) and convergence+reward (84.3%)")
    print("  → Foundation quality matters, but diminishing returns after 2K")
else:
    print("✗ 2K training does NOT provide sufficient foundation")
    print(f"  {summary['late_avg_accuracy']*100:.1f}% closer to 1K+reward (74.6%) than convergence+reward (84.3%)")
    print("  → Full convergence training is necessary for optimal reward fine-tuning")

print(f"\n=== Training Efficiency Implications ===")
conv_acc = 0.843
this_acc = summary['late_avg_accuracy']
if this_acc > 0.90 * conv_acc:  # Within 90% of convergence+reward
    print(f"✓ 2K + reward achieves {this_acc/conv_acc*100:.1f}% of convergence+reward performance")
    print(f"  Saves ~60% training time (2K vs 4.7K iterations)")
    print("  → RECOMMENDED: Use 2K + reward for training efficiency")
else:
    print(f"⚠ 2K + reward achieves {this_acc/conv_acc*100:.1f}% of convergence+reward performance")
    print(f"  Trade-off: Save ~60% training time vs. lose {(conv_acc - this_acc)*100:.1f}% accuracy")
    print("  → DECISION: Depends on accuracy vs. efficiency priorities")

print(f"\n=== EXPERIMENTAL MATRIX COMPLETE ===")
print("All 6 model configurations tested:")
print("  ✓ 1K Plastic (no reward)")
print("  ✓ 1K + Reward (training)")
print("  ✓ 2K Plastic (no reward)")
print("  ✓ 2K + Reward (THIS TEST)")
print("  ✓ Convergence (no reward)")
print("  ✓ Convergence + Reward")
print()
print("Ready for publication-quality analysis and visualization updates!")
