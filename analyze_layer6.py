#!/usr/bin/env python3
"""
Analyze Layer 6 neuron activations from converged checkpoints.
"""

import torch
import torch.nn.functional as F
from pathlib import Path
import sys

# Add BDH to path
sys.path.insert(0, str(Path(__file__).parent))
from bdh import BDH, BDHConfig

def analyze_layer_activations(checkpoint_path, num_samples=100):
    """
    Analyze neuron activations at each layer.

    Returns dict of {layer_num: {'active_neurons': count, 'total_neurons': count, 'sparsity': %}}
    """
    print(f"\nAnalyzing checkpoint: {checkpoint_path}")

    # Load checkpoint (weights_only=False needed for BDHConfig dataclass)
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    config = checkpoint['config']

    if isinstance(config, dict):
        config = BDHConfig(**config)

    print(f"Model config: {config.n_layer}L × {config.n_embd}D × {config.n_head}H")
    print(f"Layer 0 strategy: {config.layer0_strategy}")

    # Create model
    model = BDH(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Generate random test data (bytes 0-255)
    test_data = torch.randint(0, 256, (num_samples, 256), dtype=torch.long)

    layer_stats = {}

    with torch.no_grad():
        for sample_idx in range(num_samples):
            batch_input = test_data[sample_idx:sample_idx+1]

            # Manual forward pass to capture activations
            C = model.config
            B, T = batch_input.size()
            nh = C.n_head
            D = C.n_embd
            N = D * C.mlp_internal_dim_multiplier // nh

            x = model.embed(batch_input).unsqueeze(1)
            x = model.ln(x)

            for level in range(C.n_layer):
                x_latent = x @ model.encoder
                x_sparse = F.relu(x_latent)

                # Apply Layer 0 constraint if enabled
                if level == 0 and C.layer0_constraint_enabled:
                    if C.layer0_strategy == "spiral":
                        mask = torch.zeros_like(x_sparse)
                        mask[..., model.layer0_spiral_positions] = 1.0
                        x_sparse = x_sparse * mask
                    elif C.layer0_strategy == "random":
                        # Top-k selection
                        k = 256
                        topk_values, topk_indices = torch.topk(x_sparse, k, dim=-1)
                        mask = torch.zeros_like(x_sparse)
                        mask.scatter_(-1, topk_indices, 1.0)
                        x_sparse = x_sparse * mask

                # Analyze activations at this layer
                act_flat = x_sparse.reshape(-1)
                active_count = (act_flat > 0).sum().item()
                total_neurons = act_flat.numel()
                sparsity = (act_flat == 0).float().mean().item() * 100

                if level not in layer_stats:
                    layer_stats[level] = {
                        'active_neurons': [],
                        'total_neurons': total_neurons,
                        'mean_activation': [],
                        'max_activation': []
                    }

                layer_stats[level]['active_neurons'].append(active_count)
                layer_stats[level]['mean_activation'].append(act_flat[act_flat > 0].mean().item() if active_count > 0 else 0)
                layer_stats[level]['max_activation'].append(act_flat.max().item())

                # Continue forward pass
                yKV = model.attn(Q=x_sparse, K=x_sparse, V=x)
                yKV = model.ln(yKV)
                y_latent = yKV @ model.encoder_v
                y_sparse = F.relu(y_latent)
                xy_sparse = x_sparse * y_sparse
                xy_sparse = model.drop(xy_sparse)

                yMLP = (
                    xy_sparse.transpose(1, 2).reshape(B, 1, T, N * nh) @ model.decoder
                )
                y = model.ln(yMLP)
                x = model.ln(x + y)

    # Compute averages
    print("\n" + "="*80)
    print("LAYER ACTIVATION STATISTICS (averaged over 100 samples)")
    print("="*80)
    print(f"{'Layer':<8} {'Active Neurons':<18} {'Total':<12} {'Sparsity':<12} {'Mean Act':<12} {'Max Act'}")
    print("-"*80)

    for layer in range(C.n_layer):
        stats = layer_stats[layer]
        avg_active = sum(stats['active_neurons']) / len(stats['active_neurons'])
        avg_mean = sum(stats['mean_activation']) / len(stats['mean_activation'])
        avg_max = sum(stats['max_activation']) / len(stats['max_activation'])
        total = stats['total_neurons']
        sparsity = (1 - avg_active / total) * 100

        print(f"L{layer:<7} {avg_active:>10.1f} ({avg_active/total*100:>5.2f}%)  {total:<12,} {sparsity:>6.1f}%     {avg_mean:>8.4f}     {avg_max:>8.4f}")

    print("="*80)

    # Highlight Layer 6
    if 6 in layer_stats:
        stats = layer_stats[6]
        avg_active = sum(stats['active_neurons']) / len(stats['active_neurons'])
        total = stats['total_neurons']
        print(f"\n🔍 LAYER 6 FOCUS:")
        print(f"   Average active neurons: {avg_active:,.0f} out of {total:,} ({avg_active/total*100:.2f}%)")
        print(f"   Sparsity: {(1 - avg_active/total)*100:.1f}%")
        print(f"   Mean activation (when active): {sum(stats['mean_activation'])/len(stats['mean_activation']):.4f}")
        print(f"   Max activation: {sum(stats['max_activation'])/len(stats['max_activation']):.4f}")

    return layer_stats


if __name__ == "__main__":
    # Analyze both converged models

    # Random (top-k)
    random_checkpoint = Path("experiments/hierarchical_random/runs/run_20251104_171159/checkpoints/checkpoint_iter_3658.pt")
    if random_checkpoint.exists():
        print("\n" + "🎲 RANDOM (TOP-K DYNAMIC SELECTION) " + "="*50)
        analyze_layer_activations(random_checkpoint)

    # Spiral (fixed geometry)
    spiral_checkpoint = Path("experiments/hierarchical_spiral/runs/run_20251104_171156/checkpoints/checkpoint_iter_4280.pt")
    if spiral_checkpoint.exists():
        print("\n\n" + "🌀 SPIRAL (FIXED GEOMETRY MAPPING) " + "="*50)
        analyze_layer_activations(spiral_checkpoint)
