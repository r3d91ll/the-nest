"""
Training script with Conveyance Framework instrumentation

Trains BDH on Shakespeare while collecting:
- Activation sparsity metrics
- Synapse matrices at checkpoints
- Hebbian strengthening patterns
- Generation samples
"""

import os
import json
from pathlib import Path
from contextlib import nullcontext

import numpy as np
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models.bdh_instrumented import InstrumentedBDH, BDHConfig

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
dtype = (
    "bfloat16"
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    else "float16"
)
ptdtype = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}[dtype]
ctx = (
    torch.amp.autocast(device_type=device.type, dtype=ptdtype)
    if "cuda" in device.type
    else nullcontext()
)
scaler = torch.amp.GradScaler(device=device.type, enabled=(dtype == "float16"))
torch.manual_seed(1337)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

print(f"Using device: {device} with dtype {dtype}")

# Configuration
BDH_CONFIG = BDHConfig(
    n_layer=6,
    n_embd=256,
    dropout=0.1,
    n_head=4,
    mlp_internal_dim_multiplier=128,
    vocab_size=256,
)
BLOCK_SIZE = 256  # Reduced from 512 for faster training
BATCH_SIZE = 32
MAX_ITERS = 1000  # Reduced for quick experiment
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.1
LOG_FREQ = 50
EVAL_FREQ = 100  # Measure sparsity every 100 iters
CHECKPOINT_FREQ = 200

input_file_path = Path("input.txt")
output_dir = Path("results")
output_dir.mkdir(exist_ok=True)


# Fetch the tiny Shakespeare dataset
def fetch_data():
    if not input_file_path.exists():
        print("Downloading Shakespeare dataset...")
        data_url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        with open(input_file_path, "w") as f:
            f.write(requests.get(data_url).text)
        print(f"Downloaded to {input_file_path}")


def get_batch(split):
    data = np.memmap(str(input_file_path), dtype=np.uint8, mode="r")
    if split == "train":
        data = data[: int(0.9 * len(data))]
    else:
        data = data[int(0.9 * len(data)) :]
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack(
        [torch.from_numpy((data[i : i + BLOCK_SIZE]).astype(np.int64)) for i in ix]
    )
    y = torch.stack(
        [
            torch.from_numpy((data[i + 1 : i + 1 + BLOCK_SIZE]).astype(np.int64))
            for i in ix
        ]
    )
    if torch.cuda.is_available():
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(
            device, non_blocking=True
        )
    else:
        x, y = x.to(device), y.to(device)
    return x, y


def measure_sparsity(model, num_batches=5):
    """Measure activation sparsity on validation set"""
    model.eval()
    model.enable_capture()

    all_stats = []
    with torch.no_grad():
        for _ in range(num_batches):
            x, y = get_batch("val")
            # Clear previous captures
            model.internals = {
                'x_sparse': [],
                'xy_sparse': [],
                'embeddings': [],
                'layer_outputs': [],
                'synapse_usage': [],
            }
            logits, loss = model(x, y)
            stats = model.get_sparsity_stats()
            stats['loss'] = loss.item()
            all_stats.append(stats)

    model.disable_capture()
    model.train()

    # Average across batches
    avg_stats = {}
    for key in all_stats[0].keys():
        values = [s[key] for s in all_stats]
        avg_stats[key] = float(np.mean(values))

    return avg_stats


def generate_sample(model, prompt_text="To be or not to be", max_tokens=100):
    """Generate text sample"""
    model.eval()
    prompt = torch.tensor(
        bytearray(prompt_text, "utf-8"), dtype=torch.long, device=device
    ).unsqueeze(0)
    with torch.no_grad():
        generated = model.generate(prompt, max_new_tokens=max_tokens, top_k=5)
    generated_text = bytes(generated[0].cpu().numpy()).decode(errors="replace")
    model.train()
    return generated_text


if __name__ == "__main__":
    fetch_data()

    print(f"\nInitializing BDH model...")
    print(f"Config: {BDH_CONFIG}")

    model = InstrumentedBDH(BDH_CONFIG).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )

    # Training metrics
    metrics_history = {
        'iteration': [],
        'loss': [],
        'sparsity': [],
        'generation_samples': [],
    }

    # Measure initial sparsity (untrained)
    print("\n=== Initial Sparsity (Untrained) ===")
    initial_stats = measure_sparsity(model)
    print(json.dumps(initial_stats, indent=2))
    with open(output_dir / "initial_sparsity.json", "w") as f:
        json.dump(initial_stats, f, indent=2)

    # Training loop
    print(f"\n=== Starting Training ({MAX_ITERS} iterations) ===")
    x, y = get_batch("train")

    loss_acc = 0
    loss_steps = 0

    for step in range(MAX_ITERS):
        # Training step
        with ctx:
            logits, loss = model(x, y)
        x, y = get_batch("train")
        loss_acc += loss
        loss_steps += 1
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad()

        # Logging
        if step % LOG_FREQ == 0 and step > 0:
            avg_loss = loss_acc.item() / loss_steps
            print(f"Step: {step}/{MAX_ITERS} | Loss: {avg_loss:.4f}")
            metrics_history['iteration'].append(step)
            metrics_history['loss'].append(avg_loss)
            loss_acc = 0
            loss_steps = 0

        # Sparsity measurement
        if step % EVAL_FREQ == 0 and step > 0:
            print(f"\n--- Measuring sparsity at step {step} ---")
            sparsity_stats = measure_sparsity(model)
            print(f"Overall sparsity: {sparsity_stats['overall_sparsity']:.3f}")
            print(f"Layer 0 sparsity: {sparsity_stats.get('layer_0_sparsity', 0):.3f}")

            metrics_history['sparsity'].append({
                'step': step,
                'stats': sparsity_stats
            })

            # Generate sample
            sample = generate_sample(model)
            print(f"Sample: {sample[:100]}...")
            metrics_history['generation_samples'].append({
                'step': step,
                'text': sample
            })

        # Checkpoint
        if step % CHECKPOINT_FREQ == 0 and step > 0:
            print(f"\n--- Saving checkpoint at step {step} ---")
            checkpoint_dir = output_dir / f"checkpoint_{step}"
            checkpoint_dir.mkdir(exist_ok=True)

            # Save model
            torch.save({
                'step': step,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'config': BDH_CONFIG.__dict__,
            }, checkpoint_dir / "model.pt")

            # Save synapse matrices
            synapses = model.get_synapse_matrices()
            np.savez(
                checkpoint_dir / "synapses.npz",
                **synapses
            )

            # Save sparsity stats
            sparsity_stats = measure_sparsity(model)
            with open(checkpoint_dir / "sparsity.json", "w") as f:
                json.dump(sparsity_stats, f, indent=2)

            print(f"Checkpoint saved to {checkpoint_dir}")

    # Final evaluation
    print("\n=== Training Complete ===")
    print("Measuring final sparsity...")
    final_stats = measure_sparsity(model)
    print(json.dumps(final_stats, indent=2))

    with open(output_dir / "final_sparsity.json", "w") as f:
        json.dump(final_stats, f, indent=2)

    # Save final model
    torch.save({
        'step': MAX_ITERS,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': BDH_CONFIG.__dict__,
    }, output_dir / "final_model.pt")

    # Save synapse matrices
    final_synapses = model.get_synapse_matrices()
    np.savez(output_dir / "final_synapses.npz", **final_synapses)

    # Save training history
    with open(output_dir / "training_history.json", "w") as f:
        json.dump(metrics_history, f, indent=2)

    # Final generation sample
    print("\n=== Final Generation Sample ===")
    sample = generate_sample(model, "HAMLET:", 200)
    print(sample)

    with open(output_dir / "final_generation.txt", "w") as f:
        f.write(sample)

    print(f"\n✓ All results saved to {output_dir}/")
    print("  - initial_sparsity.json")
    print("  - final_sparsity.json")
    print("  - final_model.pt")
    print("  - final_synapses.npz")
    print("  - training_history.json")
    print("  - checkpoints at steps 200, 400, 600, 800")
