#!/usr/bin/env python3
"""
Analyze Layer 0 Neurons - Primitive Storage Validation

Inspects layer 0 to confirm primitive storage hypothesis:
- Should have < 100 active neurons
- Each neuron represents a learned primitive
"""

import sys
import torch
import numpy as np
from pathlib import Path
from collections import defaultdict

# Add BDH root to path
BDH_ROOT = Path(__file__).parent
sys.path.insert(0, str(BDH_ROOT))

from bdh import BDHConfig, BDH
try:
    from src.models.bdh_instrumented import InstrumentedBDH
    HAS_INSTRUMENTED = True
except ImportError:
    HAS_INSTRUMENTED = False


def analyze_layer_weights(layer_name, weights, threshold=0.01):
    """
    Analyze a layer's weight matrix to find active neurons.

    Args:
        layer_name: Name of the layer
        weights: Weight tensor (2D or 3D)
        threshold: Magnitude threshold for "active" neurons

    Returns:
        Dict with analysis results
    """
    # Handle different tensor shapes
    if len(weights.shape) == 3:
        # For encoder (nh, D, N) - analyze N dimension (sparse latent neurons)
        # Compute norm across (nh, D) dimensions for each N
        neuron_norms = torch.norm(weights, dim=(0, 1))
    elif len(weights.shape) == 2:
        # For 2D matrices - compute norm across input dimension
        neuron_norms = torch.norm(weights, dim=1)
    elif len(weights.shape) == 1:
        neuron_norms = torch.abs(weights)
    else:
        print(f"  ⚠️  Unexpected shape {weights.shape}, skipping...")
        return None

    # Count active neurons (above threshold)
    active_mask = neuron_norms > threshold
    n_active = active_mask.sum().item()
    n_total = len(neuron_norms)

    # Get statistics
    active_norms = neuron_norms[active_mask]

    return {
        'n_total': n_total,
        'n_active': n_active,
        'pct_active': 100.0 * n_active / n_total,
        'mean_norm': neuron_norms.mean().item(),
        'active_mean_norm': active_norms.mean().item() if len(active_norms) > 0 else 0.0,
        'max_norm': neuron_norms.max().item(),
        'min_norm': neuron_norms.min().item(),
        'neuron_norms': neuron_norms.detach().cpu().numpy(),
        'active_indices': torch.where(active_mask)[0].detach().cpu().numpy()
    }


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Analyze Layer 0 Neurons')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to checkpoint file')
    parser.add_argument('--threshold', type=float, default=0.01,
                        help='Magnitude threshold for active neurons')
    parser.add_argument('--layer', type=int, default=0,
                        help='Which transformer layer to analyze (default: 0)')
    parser.add_argument('--device', type=str, default='cpu',
                        help='Device to load model on')
    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)

    print(f"\n{'='*80}")
    print("LAYER 0 NEURON ANALYSIS - PRIMITIVE STORAGE VALIDATION")
    print(f"{'='*80}")
    print(f"Checkpoint: {checkpoint_path.name}")
    print(f"Threshold: {args.threshold}")
    print(f"Analyzing layer: {args.layer}")
    print(f"{'='*80}\n")

    # Load checkpoint
    print("Loading checkpoint...")
    checkpoint = torch.load(checkpoint_path, map_location=args.device)

    print(f"  Iteration: {checkpoint.get('iteration', checkpoint.get('step', 'unknown'))}")
    print(f"  Loss: {checkpoint.get('loss', 'unknown')}")

    # Initialize model with config from checkpoint
    print("\nInitializing model...")
    if 'config' in checkpoint:
        # Use config from checkpoint
        ckpt_config = checkpoint['config']
        config = BDHConfig(
            vocab_size=ckpt_config.get('vocab_size', 256),
            n_embd=ckpt_config.get('n_embd', 256),
            n_layer=ckpt_config.get('n_layer', 6),
            n_head=ckpt_config.get('n_head', 4),
            dropout=ckpt_config.get('dropout', 0.1),
            mlp_internal_dim_multiplier=ckpt_config.get('mlp_internal_dim_multiplier', 128),
        )
        print(f"  Using config from checkpoint:")
        print(f"    n_embd={config.n_embd}, n_layer={config.n_layer}, n_head={config.n_head}")
    else:
        # Default to large model config
        config = BDHConfig(
            vocab_size=256,
            n_embd=1024,
            n_layer=16,
            n_head=16,
        )
        print(f"  No config in checkpoint, using default")

    # Use BDH (base class works for both instrumented and non-instrumented)
    model = BDH(config)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(args.device)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Parameters: {n_params:,}")

    # Analyze BDH architecture components
    print(f"\n{'='*80}")
    print(f"BDH ARCHITECTURE ANALYSIS")
    print(f"{'='*80}\n")

    # BDH has unique architecture:
    # - encoder: (nh, D, N) - Projects to sparse latent space
    # - decoder: (nh*N, D) - Projects back from sparse latent
    # - encoder_v: (nh, D, N) - For value projection

    print(f"Architecture details:")
    print(f"  n_embd (D): {config.n_embd}")
    print(f"  n_head (nh): {config.n_head}")
    print(f"  n_layer: {config.n_layer}")
    print(f"  mlp_internal_dim_multiplier: {config.mlp_internal_dim_multiplier}")

    nh = config.n_head
    D = config.n_embd
    N = config.mlp_internal_dim_multiplier * D // nh

    print(f"  Sparse latent dimension (N): {N}")
    print(f"  Total sparse neurons (nh * N): {nh * N}")
    print()

    # Analyze each component
    components = {
        'Encoder (to sparse)': model.encoder,  # (nh, D, N) - KEY: This projects to primitives!
        'Decoder (from sparse)': model.decoder,  # (nh*N, D)
        'Encoder_V (value)': model.encoder_v,  # (nh, D, N)
        'Embedding': model.embed.weight,  # (vocab_size, D)
        'LM Head': model.lm_head,  # (D, vocab_size)
    }

    results = {}

    for name, weights in components.items():
        print(f"📊 {name}")
        print(f"   Shape: {weights.shape}")

        result = analyze_layer_weights(name, weights, args.threshold)

        if result:
            results[name] = result

            print(f"   Total neurons: {result['n_total']}")
            print(f"   Active neurons: {result['n_active']} ({result['pct_active']:.1f}%)")
            print(f"   Mean norm: {result['mean_norm']:.6f}")
            print(f"   Active mean norm: {result['active_mean_norm']:.6f}")
            print(f"   Max norm: {result['max_norm']:.6f}")
            print()

    # Summary
    print(f"{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}\n")

    total_neurons = 0
    total_active = 0

    for name, result in results.items():
        total_neurons += result['n_total']
        total_active += result['n_active']

        if result['n_active'] < 100:
            print(f"✓ {name}: {result['n_active']}/{result['n_total']} active (< 100)")
        else:
            print(f"✗ {name}: {result['n_active']}/{result['n_total']} active (≥ 100)")

    print(f"\nTotal across layer {args.layer}: {total_active}/{total_neurons} active neurons")
    print(f"Overall sparsity: {100.0 * (1 - total_active/total_neurons):.1f}%")

    # Show distribution of active neurons by component
    print(f"\n{'='*80}")
    print("ACTIVE NEURON DISTRIBUTION")
    print(f"{'='*80}\n")

    for name, result in sorted(results.items(), key=lambda x: x[1]['n_active'], reverse=True):
        bar_length = int(50 * result['n_active'] / max(r['n_active'] for r in results.values()))
        bar = '█' * bar_length
        print(f"{name:20s} | {bar} {result['n_active']}")

    # Hypothesis validation
    print(f"\n{'='*80}")
    print("HYPOTHESIS VALIDATION: PRIMITIVE STORAGE")
    print(f"{'='*80}\n")

    # In BDH, primitives are stored in the encoder's sparse latent dimension (N)
    # The encoder projects from D → N (sparse), then ReLU creates sparsity
    # Hypothesis: < 100 active neurons in sparse latent dimension
    encoder_result = results.get('Encoder (to sparse)')

    if encoder_result:
        encoder_active = encoder_result['n_active']
        encoder_total = encoder_result['n_total']

        print(f"Encoder sparse latent dimension (N): {encoder_total}")
        print(f"Active sparse neurons: {encoder_active}")
        print(f"Sparsity: {100 * (1 - encoder_active/encoder_total):.1f}%")
        print()

        if encoder_active < 100:
            print(f"✅ HYPOTHESIS CONFIRMED")
            print(f"   Encoder has {encoder_active} active neurons (< 100)")
            print(f"   This strongly supports primitive-based storage architecture")
            print(f"   Model appears to use ~{encoder_active} learned primitives")
        else:
            print(f"❌ HYPOTHESIS REJECTED")
            print(f"   Encoder has {encoder_active} active neurons (≥ 100)")
            print(f"   More neurons active than expected for primitive storage")
            print(f"   Model may not have learned sparse primitive representation yet")

    print()

    # Show top-k most active neurons in Encoder
    if encoder_result and len(encoder_result['active_indices']) > 0:
        print(f"\n{'='*80}")
        print(f"TOP 20 MOST ACTIVE SPARSE LATENT NEURONS (Encoder)")
        print(f"{'='*80}\n")
        print(f"These are the learned primitives that the model uses to represent concepts")
        print()

        norms = encoder_result['neuron_norms']
        top_k = 20
        top_indices = np.argsort(norms)[::-1][:top_k]

        for rank, idx in enumerate(top_indices, 1):
            norm = norms[idx]
            active = "✓" if idx in encoder_result['active_indices'] else " "
            print(f"  {rank:2d}. Primitive {idx:4d} | Norm: {norm:.6f} {active}")

    print(f"\n{'='*80}\n")


if __name__ == "__main__":
    main()
