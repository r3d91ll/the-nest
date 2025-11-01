"""
Undergraduate Math Training Script

Train BDH on undergraduate math expressions to test Layer 0 = Foundational Math Primitives hypothesis

Hypothesis: Layer 0 represents foundational mathematical primitives
- Prediction: Layer 0 dominant (max > 95)
- If Layer 0 > GSM8K (89.3) → Undergraduate calculus, linear algebra, statistics is MORE fundamental
- If Layer 0 ≈ GSM8K → GSM8K IS pure arithmetic
- If Layer 0 < GSM8K → GSM8K has additional complexity

Configuration:
- 6 layers, 256 dim, 4 heads (same as Shakespeare/ARC/GSM8K)
- 1000 iterations for comparability
- Byte-level encoding (vocab_size=256)
- Dataset: 10,000 expressions (128 KB)
"""

import os
import json
from pathlib import Path
from contextlib import nullcontext
import numpy as np
import torch
import torch.nn as nn

from src.models.bdh_instrumented import InstrumentedBDH, BDHConfig

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float16"
ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
ctx = torch.amp.autocast(device_type=device.type, dtype=ptdtype) if "cuda" in device.type else nullcontext()
scaler = torch.amp.GradScaler(device=device.type, enabled=(dtype == "float16"))
torch.manual_seed(1337)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

print(f"Using device: {device} with dtype {dtype}")

# Configuration - ARITHMETIC DATASET
BDH_CONFIG = BDHConfig(n_layer=6, n_embd=256, dropout=0.1, n_head=4, mlp_internal_dim_multiplier=128, vocab_size=256)
BLOCK_SIZE = 256
BATCH_SIZE = 32
MAX_ITERS = 1000
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.1
LOG_FREQ = 50
EVAL_FREQ = 100
CHECKPOINT_FREQ = 200

# ARITHMETIC DATASET PATHS
input_file_path = Path("training-datasets/math-primitives/undergrad/problems.txt")
output_dir = Path("experiments/math_undergrad/results")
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
print(f"\n=== Starting Training ({MAX_ITERS} iterations) ===")
print("Testing Foundational Math Primitives Hypothesis")
print("Prediction: Layer 0 dominant (max > 95) - Foundational arithmetic operations")
print()

model.train()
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
        print(f"\n--- Measuring sparsity at step {iter_num + 1} ---")
        model.eval()
        x_val, y_val = get_batch("val")
        model.enable_capture()
        with torch.no_grad():
            logits, loss_val = model(x_val, y_val)
        stats = model.get_sparsity_stats()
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
        torch.save({"model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "step": iter_num + 1}, checkpoint_dir / "model.pt")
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
final_sparsity = model.get_sparsity_stats()
print(json.dumps(final_sparsity, indent=2))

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
torch.save({"model_state_dict": model.state_dict(), "step": MAX_ITERS}, output_dir / "final_model.pt")
synapses = model.get_synapse_matrices()
np.savez(output_dir / "final_synapses.npz", **synapses)
with open(output_dir / "initial_sparsity.json", "w") as f:
    json.dump(initial_sparsity, f, indent=2)
with open(output_dir / "final_sparsity.json", "w") as f:
    json.dump(final_sparsity, f, indent=2)
print("  - initial_sparsity.json")
print("  - final_sparsity.json")
print("  - final_model.pt")
print("  - final_synapses.npz")
print(f"  - checkpoints at steps {', '.join([str(i) for i in range(CHECKPOINT_FREQ, MAX_ITERS+1, CHECKPOINT_FREQ)])}")
print("\nNext: Run layer analysis to test hypothesis")
print("  python experiments/math_undergrad/code/analyze_arithmetic_layers.py")
