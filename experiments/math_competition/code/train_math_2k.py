"""
MATH Competition - 2K Plasticity Training (GPU1)

Train BDH for 2000 iterations to test scaling hypothesis.

Research Question:
Was 1000 iterations insufficient? Can we achieve >90% accuracy on final 25%
of test data with more upfront training (no reward modulation)?

Experiment Design:
- Train for 2000 iterations (2x original plastic model)
- Same architecture, same data, just more training
- Test with continuous inference to measure final performance
- Compare to 1K plastic model and reward-modulated model

Hypothesis:
If more training solves the problem, then:
- Final accuracy should be >90%
- Last 25% of test data should show strong performance
- Training loss should continue decreasing

If reward feedback is necessary:
- Performance will plateau below 90%
- Training won't help as much as reward modulation did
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

# Configuration - 2K ITERATIONS
BDH_CONFIG = BDHConfig(n_layer=6, n_embd=256, dropout=0.1, n_head=4, mlp_internal_dim_multiplier=128, vocab_size=256)
BLOCK_SIZE = 256
BATCH_SIZE = 32
MAX_ITERS = 2000  # 2x original plastic model
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.1
LOG_FREQ = 50
EVAL_FREQ = 100
CHECKPOINT_FREQ = 500

# MATH DATASET PATHS
input_file_path = Path("training-datasets/MATH/train.txt")
output_dir = Path("experiments/math_competition/results_plastic_2k")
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

def calculate_accuracy(logits, targets):
    """Calculate token-level accuracy for comparison to reward model"""
    preds = torch.argmax(logits, dim=-1)
    correct = (preds == targets).float()
    return correct.mean().item()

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
    initial_accuracy = calculate_accuracy(logits, y)
initial_sparsity = model.get_sparsity_stats()
print(json.dumps(initial_sparsity, indent=2))
print(f"Initial accuracy: {initial_accuracy:.4f}")
model.disable_capture()

# Training
print(f"\n=== Starting 2K Plasticity Training ({MAX_ITERS} iterations) ===")
print("Testing scaling hypothesis: Does more training → better performance?")
print("Goal: Achieve >90% accuracy on final 25% of test data")
print()

model.train()
training_history = []
accuracy_history = []

for iter_num in range(MAX_ITERS):
    x, y = get_batch("train")

    with ctx:
        logits, loss = model(x, y)

    # Track accuracy for comparison
    with torch.no_grad():
        accuracy = calculate_accuracy(logits, y)
    accuracy_history.append(accuracy)

    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    if (iter_num + 1) % LOG_FREQ == 0:
        recent_acc = np.mean(accuracy_history[-LOG_FREQ:])
        print(f"Step: {iter_num + 1}/{MAX_ITERS} | Loss: {loss.item():.4f} | Accuracy: {recent_acc:.4f}")

    if (iter_num + 1) % EVAL_FREQ == 0:
        print(f"\n--- Eval at step {iter_num + 1} ---")
        model.eval()
        x_val, y_val = get_batch("val")
        model.enable_capture()
        with torch.no_grad():
            logits_val, loss_val = model(x_val, y_val)
            val_accuracy = calculate_accuracy(logits_val, y_val)
        stats = model.get_sparsity_stats()

        training_history.append({
            'step': iter_num + 1,
            'train_loss': loss.item(),
            'train_accuracy': np.mean(accuracy_history[-EVAL_FREQ:]),
            'val_loss': loss_val.item(),
            'val_accuracy': val_accuracy,
        })

        print(f"Val Loss: {loss_val.item():.4f} | Val Accuracy: {val_accuracy:.4f}")
        print(f"Overall sparsity: {stats['overall_sparsity']:.3f}")
        print(f"Layer 0 sparsity: {stats['layer_0_sparsity']:.3f}")
        print(f"Layer 1 sparsity: {stats['layer_1_sparsity']:.3f}")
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
            "accuracy_history": accuracy_history,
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
    final_accuracy = calculate_accuracy(logits, y)
final_sparsity = model.get_sparsity_stats()
print(json.dumps(final_sparsity, indent=2))
print(f"Final accuracy: {final_accuracy:.4f}")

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
    "accuracy_history": accuracy_history,
}, output_dir / "final_model.pt")
synapses = model.get_synapse_matrices()
np.savez(output_dir / "final_synapses.npz", **synapses)

with open(output_dir / "initial_sparsity.json", "w") as f:
    json.dump(initial_sparsity, f, indent=2)
with open(output_dir / "final_sparsity.json", "w") as f:
    json.dump(final_sparsity, f, indent=2)
with open(output_dir / "training_history.json", "w") as f:
    json.dump(training_history, f, indent=2)
with open(output_dir / "accuracy_history.json", "w") as f:
    json.dump(accuracy_history, f)

# Accuracy analysis
print("\n=== Accuracy Trajectory ===")
early_acc = np.mean(accuracy_history[:len(accuracy_history)//4])
late_acc = np.mean(accuracy_history[-len(accuracy_history)//4:])
print(f"Early training accuracy (first 25%): {early_acc:.4f}")
print(f"Late training accuracy (last 25%): {late_acc:.4f}")
print(f"Improvement: {late_acc - early_acc:.4f}")
print(f"Final average accuracy: {np.mean(accuracy_history):.4f}")

print("\nComparison to other models:")
print("  1K Plastic: ~45% final accuracy (estimated)")
print("  1K Reward:  73.1% final accuracy")
print(f"  2K Plastic: {final_accuracy*100:.1f}% final accuracy")

print("\nNext: Test 2K plastic model with continuous inference")
print("  python experiments/math_competition/code/test_plasticity_2k.py")
