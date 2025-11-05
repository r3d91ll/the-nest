#!/usr/bin/env python3
"""Quick check of Layer 6 activations (10 samples only for speed)"""

import torch
import torch.nn.functional as F
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from bdh import BDH, BDHConfig

checkpoint_path = Path("experiments/hierarchical_random/runs/run_20251104_171159/checkpoints/checkpoint_iter_3658.pt")

print(f"Loading checkpoint...")
checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
config = checkpoint['config']
if isinstance(config, dict):
    config = BDHConfig(**config)

print(f"Creating model: {config.n_layer}L × {config.n_embd}D")
model = BDH(config)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

print(f"Running 10 forward passes to analyze Layer 6...")

test_data = torch.randint(0, 256, (10, 256), dtype=torch.long)
layer6_active = []

with torch.no_grad():
    for i in range(10):
        batch_input = test_data[i:i+1]

        C = model.config
        B, T = batch_input.size()
        nh = C.n_head
        D = C.n_embd
        N = D * C.mlp_internal_dim_multiplier // nh

        x = model.embed(batch_input).unsqueeze(1)
        x = model.ln(x)

        for level in range(7):  # Only go up to layer 6
            x_latent = x @ model.encoder
            x_sparse = F.relu(x_latent)

            if level == 6:
                # Analyze Layer 6
                act_flat = x_sparse.reshape(-1)
                active = (act_flat > 0).sum().item()
                total = act_flat.numel()
                layer6_active.append(active)
                print(f"  Sample {i+1}: {active:,} / {total:,} active ({active/total*100:.2f}%)")
                break

            # Continue forward
            yKV = model.attn(Q=x_sparse, K=x_sparse, V=x)
            yKV = model.ln(yKV)
            y_latent = yKV @ model.encoder_v
            y_sparse = F.relu(y_latent)
            xy_sparse = x_sparse * y_sparse
            xy_sparse = model.drop(xy_sparse)
            yMLP = (xy_sparse.transpose(1, 2).reshape(B, 1, T, N * nh) @ model.decoder)
            y = model.ln(yMLP)
            x = model.ln(x + y)

avg_active = sum(layer6_active) / len(layer6_active)
total = act_flat.numel()
print(f"\n🔍 LAYER 6 AVERAGE:")
print(f"   Active neurons: {avg_active:,.0f} / {total:,} ({avg_active/total*100:.2f}%)")
print(f"   Sparsity: {(1 - avg_active/total)*100:.1f}%")
