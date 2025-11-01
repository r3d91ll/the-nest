"""
MATH Competition - Plasticity Test (Option 3: Continuous Inference)

Test plastic model's performance trajectory during continuous inference.
Tests if maintained Hebbian plasticity enables online improvement.

Experiment Design:
- Load partially-trained plastic model (1000 iterations)
- Run continuous inference on 10,000 test problems (in order)
- Track loss trajectory within and across batches
- NO weight updates - purely observational
- Hypothesis: Performance may improve during continuous inference

Key Metrics:
- Loss trajectory: Early vs Late test problems
- Within-batch trends: Does loss decrease as inference continues?
- Across-batch trends: Do later batches show better performance?
- Activation patterns: How do layer activations evolve?

This tests Option 3 before implementing Option 2 (Hebbian modulation).
"""

import os
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from src.models.bdh_instrumented import InstrumentedBDH, BDHConfig

# Force GPU 1 (same as training)
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
device = torch.device("cuda")
dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
ctx = torch.amp.autocast(device_type="cuda", dtype=ptdtype)
torch.manual_seed(1337)

print(f"Using GPU 1 with dtype {dtype}")

# Configuration - MUST match training
BDH_CONFIG = BDHConfig(n_layer=6, n_embd=256, dropout=0.1, n_head=4, mlp_internal_dim_multiplier=128, vocab_size=256)
BLOCK_SIZE = 256
BATCH_SIZE = 32

# Test configuration
NUM_TEST_PROBLEMS = 10000  # Full test set
BATCHES_PER_CHECKPOINT = 10  # Track every 10 batches (320 problems)
CAPTURE_ACTIVATIONS_FREQ = 50  # Capture layer activations every 50 batches

# Paths
model_path = Path("experiments/math_competition/results_plastic/final_model.pt")
test_data_path = Path("training-datasets/MATH/train.txt")  # Using train file's val split
output_dir = Path("experiments/math_competition/results_plastic_test")
output_dir.mkdir(exist_ok=True)

print(f"\n=== MATH Plasticity Test (Option 3) ===")
print(f"Model: {model_path}")
print(f"Test problems: {NUM_TEST_PROBLEMS}")
print(f"Hypothesis: Plastic model improves during continuous inference")
print()

# Load model
print("Loading plastic model...")
checkpoint = torch.load(model_path)
model = InstrumentedBDH(BDH_CONFIG).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"✓ Loaded model from step {checkpoint['step']}")

# Load test data (use validation split from training)
print("\nLoading test data...")
data = np.memmap(str(test_data_path), dtype=np.uint8, mode="r")
test_data = data[int(0.9 * len(data)):]  # Validation split
print(f"✓ Loaded {len(test_data)} bytes of test data")

def get_sequential_batch(start_idx, batch_size=BATCH_SIZE):
    """Get sequential batch from test data (NO shuffling)"""
    # Ensure we don't go past end of data
    max_start = len(test_data) - BLOCK_SIZE - 1
    indices = []
    for i in range(batch_size):
        idx = (start_idx + i * (BLOCK_SIZE + 1)) % max_start
        indices.append(idx)

    x = torch.stack([torch.from_numpy((test_data[i : i + BLOCK_SIZE]).astype(np.int64)) for i in indices])
    y = torch.stack([torch.from_numpy((test_data[i + 1 : i + 1 + BLOCK_SIZE]).astype(np.int64)) for i in indices])
    x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x, y

# Continuous Inference Test
print("\n=== Starting Continuous Inference Test ===")
print(f"Processing {NUM_TEST_PROBLEMS // BATCH_SIZE} batches ({NUM_TEST_PROBLEMS} problems)")
print(f"Tracking trajectory every {BATCHES_PER_CHECKPOINT} batches")
print()

trajectory = []
activation_snapshots = []
batch_losses = []

num_batches = NUM_TEST_PROBLEMS // BATCH_SIZE

with torch.no_grad():
    for batch_idx in tqdm(range(num_batches), desc="Continuous Inference"):
        # Get sequential batch (maintains inference continuity)
        start_idx = batch_idx * BATCH_SIZE * (BLOCK_SIZE + 1)
        x, y = get_sequential_batch(start_idx)

        # Forward pass
        with ctx:
            logits, loss = model(x, y)

        batch_loss = loss.item()
        batch_losses.append(batch_loss)

        # Track trajectory at checkpoints
        if (batch_idx + 1) % BATCHES_PER_CHECKPOINT == 0:
            recent_losses = batch_losses[-BATCHES_PER_CHECKPOINT:]
            trajectory.append({
                'batch': batch_idx + 1,
                'problems_processed': (batch_idx + 1) * BATCH_SIZE,
                'current_loss': batch_loss,
                'avg_loss_last_10_batches': np.mean(recent_losses),
                'min_loss_last_10_batches': np.min(recent_losses),
                'max_loss_last_10_batches': np.max(recent_losses),
            })

            print(f"\n--- Checkpoint at batch {batch_idx + 1} ({(batch_idx + 1) * BATCH_SIZE} problems) ---")
            print(f"Current loss: {batch_loss:.4f}")
            print(f"Avg loss (last 10 batches): {np.mean(recent_losses):.4f}")
            print(f"Overall avg loss: {np.mean(batch_losses):.4f}")

        # Capture activations periodically
        if (batch_idx + 1) % CAPTURE_ACTIVATIONS_FREQ == 0:
            model.enable_capture()
            with ctx:
                logits_cap, _ = model(x, y)
            stats = model.get_sparsity_stats()
            activation_snapshots.append({
                'batch': batch_idx + 1,
                'problems_processed': (batch_idx + 1) * BATCH_SIZE,
                'sparsity': stats,
            })
            model.disable_capture()

# Final Analysis
print("\n=== Continuous Inference Complete ===")
print(f"Total batches: {len(batch_losses)}")
print(f"Total problems: {len(batch_losses) * BATCH_SIZE}")

# Trajectory analysis
early_losses = batch_losses[:len(batch_losses)//4]  # First 25%
late_losses = batch_losses[-len(batch_losses)//4:]  # Last 25%

print("\n=== Trajectory Analysis ===")
print(f"Early problems (first 25%): Avg loss = {np.mean(early_losses):.4f}")
print(f"Late problems (last 25%): Avg loss = {np.mean(late_losses):.4f}")
print(f"Improvement: {np.mean(early_losses) - np.mean(late_losses):.4f}")
print(f"Percent change: {((np.mean(late_losses) - np.mean(early_losses)) / np.mean(early_losses) * 100):.2f}%")

# Trend analysis
print("\n=== Trend Analysis ===")
# Divide into 10 segments
segment_size = len(batch_losses) // 10
segments = []
for i in range(10):
    segment = batch_losses[i*segment_size:(i+1)*segment_size]
    segments.append({
        'segment': i+1,
        'avg_loss': np.mean(segment),
        'std_loss': np.std(segment),
        'min_loss': np.min(segment),
        'max_loss': np.max(segment),
    })
    print(f"Segment {i+1} (problems {i*segment_size*BATCH_SIZE}-{(i+1)*segment_size*BATCH_SIZE}): "
          f"Avg={np.mean(segment):.4f} ± {np.std(segment):.4f}")

# Linear regression to detect trend
from sklearn.linear_model import LinearRegression
X = np.arange(len(batch_losses)).reshape(-1, 1)
y = np.array(batch_losses).reshape(-1, 1)
reg = LinearRegression().fit(X, y)
slope = reg.coef_[0][0]
print(f"\nLinear trend: slope = {slope:.6f}")
if slope < 0:
    print(f"✓ IMPROVING: Loss decreasing at {abs(slope):.6f} per batch")
else:
    print(f"✗ DEGRADING: Loss increasing at {slope:.6f} per batch")

# Save results
print("\n=== Saving Results ===")

# Save full batch losses
with open(output_dir / "batch_losses.json", "w") as f:
    json.dump(batch_losses, f)
print(f"✓ Saved batch_losses.json ({len(batch_losses)} batches)")

# Save trajectory
with open(output_dir / "trajectory.json", "w") as f:
    json.dump(trajectory, f, indent=2)
print(f"✓ Saved trajectory.json ({len(trajectory)} checkpoints)")

# Save activation snapshots
with open(output_dir / "activation_snapshots.json", "w") as f:
    json.dump(activation_snapshots, f, indent=2)
print(f"✓ Saved activation_snapshots.json ({len(activation_snapshots)} snapshots)")

# Save segment analysis
with open(output_dir / "segment_analysis.json", "w") as f:
    json.dump(segments, f, indent=2)
print(f"✓ Saved segment_analysis.json")

# Save summary
summary = {
    'total_batches': len(batch_losses),
    'total_problems': len(batch_losses) * BATCH_SIZE,
    'early_avg_loss': float(np.mean(early_losses)),
    'late_avg_loss': float(np.mean(late_losses)),
    'improvement': float(np.mean(early_losses) - np.mean(late_losses)),
    'percent_change': float((np.mean(late_losses) - np.mean(early_losses)) / np.mean(early_losses) * 100),
    'linear_slope': float(slope),
    'overall_avg_loss': float(np.mean(batch_losses)),
    'overall_std_loss': float(np.std(batch_losses)),
}

with open(output_dir / "summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print(f"✓ Saved summary.json")

print(f"\n✓ All results saved to {output_dir}/")
print("\n=== Next Steps ===")
print("1. Analyze trajectory.json to visualize loss over time")
print("2. If improvement detected, implement Option 2 (Hebbian modulation)")
print("3. Compare with convergence model results (when GPU0 completes)")
print("\nHypothesis Result:")
if slope < -0.0001:  # Meaningful improvement threshold
    print(f"✓ SUPPORTED: Model shows continuous improvement (slope={slope:.6f})")
    print("  → Plasticity enables online learning during inference")
    print("  → Proceed to Option 2: Hebbian reward modulation")
else:
    print(f"✗ NOT SUPPORTED: No significant improvement detected (slope={slope:.6f})")
    print("  → Plasticity alone may not be sufficient")
    print("  → Consider Option 2 anyway to test reward-guided learning")
