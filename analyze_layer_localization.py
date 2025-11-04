#!/usr/bin/env python3
"""
Analyze Layer Localization - Test if primitives naturally activate L0-3

Tests the hypothesis from LAYERED_GROKKING_STRATEGY.md:
- Character-level inputs should activate L0-3 preferentially
- Higher layers (L4+) should show lower activation for primitives
"""

import torch
import numpy as np
from pathlib import Path
from collections import defaultdict
import json

# Import model
from bdh import BDH, BDHConfig


def load_checkpoint(checkpoint_path):
    """Load trained model from checkpoint"""
    print(f"Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)

    config = BDHConfig(
        n_layer=16,
        n_embd=1024,
        n_head=16,
        vocab_size=256,
        mlp_internal_dim_multiplier=128,
        dropout=0.0  # No dropout for analysis
    )

    model = BDH(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    return model, config


def measure_layer_activations(model, input_ids, layer_range=None):
    """
    Measure activation magnitudes per layer

    Returns dict: {layer_idx: mean_activation_magnitude}
    """
    activations = {}

    with torch.no_grad():
        B, T = input_ids.size()
        D = model.config.n_embd
        nh = model.config.n_head
        N = D * model.config.mlp_internal_dim_multiplier // nh

        x = model.embed(input_ids).unsqueeze(1)
        x = model.ln(x)

        for level in range(model.config.n_layer):
            if layer_range and level not in layer_range:
                # Still need to compute for model flow
                x_latent = x @ model.encoder
                x_sparse = torch.nn.functional.relu(x_latent)

                if level == 0:
                    center_start = (N - 256) // 2
                    center_end = center_start + 256
                    mask = torch.zeros_like(x_sparse)
                    mask[..., center_start:center_end] = 1.0
                    x_sparse = x_sparse * mask

                yKV = model.attn(Q=x_sparse, K=x_sparse, V=x)
                yKV = model.ln(yKV)
                y_latent = yKV @ model.encoder_v
                y_sparse = torch.nn.functional.relu(y_latent)
                xy_sparse = x_sparse * y_sparse
                xy_sparse = model.drop(xy_sparse)
                yMLP = xy_sparse.transpose(1, 2).reshape(B, 1, T, N * nh) @ model.decoder
                y = model.ln(yMLP)
                x = model.ln(x + y)
                continue

            # Compute activations
            x_latent = x @ model.encoder
            x_sparse = torch.nn.functional.relu(x_latent)

            # Apply Layer 0 constraint if needed
            if level == 0:
                center_start = (N - 256) // 2
                center_end = center_start + 256
                mask = torch.zeros_like(x_sparse)
                mask[..., center_start:center_end] = 1.0
                x_sparse = x_sparse * mask

            # Measure activation magnitude
            activation_magnitude = x_sparse.abs().mean().item()
            activations[level] = activation_magnitude

            # Continue forward pass
            yKV = model.attn(Q=x_sparse, K=x_sparse, V=x)
            yKV = model.ln(yKV)
            y_latent = yKV @ model.encoder_v
            y_sparse = torch.nn.functional.relu(y_latent)
            xy_sparse = x_sparse * y_sparse
            xy_sparse = model.drop(xy_sparse)
            yMLP = xy_sparse.transpose(1, 2).reshape(B, 1, T, N * nh) @ model.decoder
            y = model.ln(yMLP)
            x = model.ln(x + y)

    return activations


def analyze_primitive_localization(model, samples=100):
    """
    Test if character primitives activate L0-3 more than L4+

    Samples random character sequences and measures layer activations
    """
    print("\n" + "="*80)
    print("ANALYZING PRIMITIVE LOCALIZATION")
    print("="*80)

    all_activations = defaultdict(list)

    # Generate random character sequences (pure primitives)
    for _ in range(samples):
        # Random sequence of 32 characters (primitives)
        char_seq = torch.randint(0, 256, (1, 32))

        # Measure layer activations
        activations = measure_layer_activations(model, char_seq)

        for layer, mag in activations.items():
            all_activations[layer].append(mag)

    # Calculate statistics
    layer_stats = {}
    for layer in range(16):
        mags = all_activations[layer]
        layer_stats[layer] = {
            'mean': np.mean(mags),
            'std': np.std(mags),
            'min': np.min(mags),
            'max': np.max(mags)
        }

    # Print results
    print("\nLayer-wise Activation Magnitudes for Primitive Inputs:")
    print("-" * 80)
    print(f"{'Layer':<8} {'Mean':>12} {'Std':>12} {'Min':>12} {'Max':>12}")
    print("-" * 80)

    for layer in range(16):
        stats = layer_stats[layer]
        print(f"L{layer:<7} {stats['mean']:>12.6f} {stats['std']:>12.6f} "
              f"{stats['min']:>12.6f} {stats['max']:>12.6f}")

    # Calculate localization score
    lower_layers = [0, 1, 2, 3]
    higher_layers = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]

    lower_activation = np.mean([layer_stats[l]['mean'] for l in lower_layers])
    higher_activation = np.mean([layer_stats[l]['mean'] for l in higher_layers])

    localization_ratio = lower_activation / higher_activation if higher_activation > 0 else 0

    print("\n" + "="*80)
    print("LOCALIZATION ANALYSIS")
    print("="*80)
    print(f"Lower layers (L0-3) mean activation:  {lower_activation:.6f}")
    print(f"Higher layers (L4-15) mean activation: {higher_activation:.6f}")
    print(f"Localization ratio (L0-3 / L4-15):    {localization_ratio:.3f}")
    print()

    if localization_ratio > 1.5:
        print("✅ STRONG localization: Primitives activate L0-3 preferentially")
    elif localization_ratio > 1.1:
        print("✓ WEAK localization: Primitives show slight L0-3 preference")
    else:
        print("✗ NO localization: Primitives activate all layers equally")

    # Test Layer 0 specifically (should use 256 center neurons)
    print("\n" + "="*80)
    print("LAYER 0 CONSTRAINT VERIFICATION")
    print("="*80)

    # Check if Layer 0 activations are constrained
    test_input = torch.randint(0, 256, (1, 32))

    with torch.no_grad():
        x = model.embed(test_input).unsqueeze(1)
        x = model.ln(x)

        # Layer 0
        x_latent = x @ model.encoder
        x_sparse = torch.nn.functional.relu(x_latent)

        # Before constraint
        pre_constraint_active = (x_sparse > 0).sum().item()

        # Apply constraint
        N = model.config.n_embd * model.config.mlp_internal_dim_multiplier // model.config.n_head
        center_start = (N - 256) // 2
        center_end = center_start + 256
        mask = torch.zeros_like(x_sparse)
        mask[..., center_start:center_end] = 1.0
        x_sparse_constrained = x_sparse * mask

        # After constraint
        post_constraint_active = (x_sparse_constrained > 0).sum().item()

        # Check center neurons
        center_activations = x_sparse_constrained[..., center_start:center_end]
        center_active = (center_activations > 0).sum().item()

        print(f"Total neurons per head: {N}")
        print(f"Center neuron range: {center_start}-{center_end} (256 neurons)")
        print(f"Active neurons before constraint: {pre_constraint_active}")
        print(f"Active neurons after constraint:  {post_constraint_active}")
        print(f"Active center neurons: {center_active}")
        print(f"Constraint effectiveness: {post_constraint_active / pre_constraint_active * 100:.1f}% of original")

    return layer_stats, localization_ratio


def main():
    checkpoint_path = Path("experiments/phase3_text_only_control/runs/phase33a_20251103_125250/checkpoints/convergence90_iter_5260.pt")

    if not checkpoint_path.exists():
        print(f"ERROR: Checkpoint not found: {checkpoint_path}")
        return

    print("="*80)
    print("LAYER LOCALIZATION ANALYSIS - Phase 3a")
    print("="*80)
    print(f"Checkpoint: {checkpoint_path}")
    print()

    model, config = load_checkpoint(checkpoint_path)

    print(f"Model: {config.n_layer} layers × {config.n_embd}D × {config.n_head} heads")
    print(f"Total parameters: ~403M")
    print(f"Layer 0 constraint: 256 center neurons (out of 8,192 per head)")
    print()

    # Analyze primitive localization
    layer_stats, localization_ratio = analyze_primitive_localization(model, samples=100)

    # Save results
    output_dir = Path("results/phase3a_layer_localization")
    output_dir.mkdir(parents=True, exist_ok=True)

    results = {
        'checkpoint': str(checkpoint_path),
        'model_config': {
            'n_layer': config.n_layer,
            'n_embd': config.n_embd,
            'n_head': config.n_head,
            'vocab_size': config.vocab_size
        },
        'layer_stats': {str(k): v for k, v in layer_stats.items()},
        'localization_ratio': localization_ratio,
        'interpretation': (
            'strong_localization' if localization_ratio > 1.5 else
            'weak_localization' if localization_ratio > 1.1 else
            'no_localization'
        )
    }

    output_file = output_dir / 'localization_analysis.json'
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\n✅ Results saved to: {output_file}")


if __name__ == '__main__':
    main()
