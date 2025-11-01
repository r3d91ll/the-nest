#!/usr/bin/env python3
"""
Activation Density Analysis

Analyzes the density of active pathways at each layer to test
the hypothesis that representational density grows exponentially with depth.

Theory: If primitive counts increase with depth (60 → 175), even though
weights are shared, the effective connections (active pathways) should grow,
potentially causing semantic overcrowding at higher abstraction layers.

Since BDH uses shared weights across all layers, we measure density by:
1. Sampling diverse activations across many inputs
2. Counting how many dimensions are actively used per layer
3. Measuring sparsity and effective connectivity
"""

import os
import sys
import json
import numpy as np
import torch
from pathlib import Path
from typing import Dict, List
from collections import defaultdict

# Add parent directories to path
sys.path.insert(0, os.path.abspath('../../..'))
sys.path.insert(0, os.path.abspath('.'))

from bdh import BDHConfig
from src.models.bdh_instrumented import InstrumentedBDH

# Paths
RUNS_DIR = Path(__file__).parent.parent / "runs"
DATA_DIR = Path(__file__).parent.parent / "data" / "processed"

# Device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")


def load_model(checkpoint_path: Path) -> InstrumentedBDH:
    """Load trained model from checkpoint"""
    print(f"\nLoading model from {checkpoint_path}...")

    config = BDHConfig(
        vocab_size=256,
        n_embd=256,
        n_layer=6,
        n_head=4,
    )

    model = InstrumentedBDH(config)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    iteration = checkpoint.get('iteration', 'unknown')
    print(f"✓ Model loaded (iteration {iteration})")
    return model


def sample_activations(model: InstrumentedBDH, n_samples: int = 1000) -> Dict:
    """
    Sample activations from diverse inputs across multiple domains.

    Returns:
        Dictionary with per-layer activation statistics
    """
    print("\n" + "="*70)
    print("SAMPLING ACTIVATIONS FROM DIVERSE INPUTS")
    print("="*70)

    # Load diverse data
    texts = []
    for domain in ['MATH', 'arc', 'logic_reasoning', 'mbpp']:
        filepath = DATA_DIR / domain / "test.txt"
        if filepath.exists():
            with open(filepath, 'r') as f:
                text = f.read()[:50000]  # First 50k chars
                texts.append(text)
                print(f"  ✓ {domain}: {len(text)} chars")

    combined_text = "\n".join(texts)
    print(f"\nTotal text: {len(combined_text)} chars")
    print(f"Sampling {n_samples} random sequences...")

    # Collect activations
    BLOCK_SIZE = 256
    model.enable_capture()
    layer_activations = defaultdict(list)

    with torch.no_grad():
        tokens = list(combined_text.encode('utf-8', errors='ignore'))

        for i in range(n_samples):
            max_start = len(tokens) - BLOCK_SIZE - 1
            if max_start <= 0:
                continue

            start = np.random.randint(0, max_start)
            x = tokens[start:start + BLOCK_SIZE]
            x_tensor = torch.tensor([x], dtype=torch.long, device=device)

            # Forward pass with capture
            model.internals = {
                'layer_outputs': [],
                'x_sparse': [],
                'xy_sparse': [],
                'embeddings': [],
                'synapse_usage': []
            }

            _ = model(x_tensor, None)

            # Collect activations from each layer
            for layer_idx, layer_output in enumerate(model.internals['layer_outputs']):
                # layer_output shape: [batch=1, seq=256, embd=256]
                activations = layer_output[0].cpu().numpy()  # [256, 256]
                layer_activations[layer_idx].append(activations)

            if (i + 1) % 200 == 0:
                print(f"  Sampled {i+1}/{n_samples}...", end='\r')

    model.disable_capture()
    print(f"\n✓ Collected activations from {n_samples} samples")

    return layer_activations


def analyze_layer_density(
    activations: List[np.ndarray],
    layer_idx: int,
    threshold_percentile: float = 10.0
) -> Dict:
    """
    Analyze activation density for a single layer.

    Args:
        activations: List of activation matrices [seq, embd]
        layer_idx: Layer index
        threshold_percentile: Percentile for "active" threshold

    Returns:
        Dictionary with density metrics
    """
    # Stack all activations: [n_samples, seq, embd]
    all_acts = np.stack(activations, axis=0)  # [n_samples, 256, 256]

    # Flatten across samples and sequence
    flat_acts = all_acts.reshape(-1, all_acts.shape[-1])  # [n_samples * seq, embd]

    # Compute activation statistics per dimension
    dim_means = flat_acts.mean(axis=0)  # [embd]
    dim_maxes = flat_acts.max(axis=0)   # [embd]
    dim_stds = flat_acts.std(axis=0)    # [embd]

    # Define "active dimensions" as those exceeding threshold
    threshold = np.percentile(np.abs(flat_acts).flatten(), 100 - threshold_percentile)

    # Count dimensions with significant activation
    active_dims = (dim_maxes > threshold).sum()
    total_dims = len(dim_maxes)
    density_pct = (active_dims / total_dims) * 100.0

    # Measure effective rank using singular values
    # Sample subset for efficiency
    sample_size = min(1000, flat_acts.shape[0])
    sample_indices = np.random.choice(flat_acts.shape[0], sample_size, replace=False)
    sample_acts = flat_acts[sample_indices]

    # Center the data
    sample_centered = sample_acts - sample_acts.mean(axis=0)

    # SVD
    U, S, Vh = np.linalg.svd(sample_centered, full_matrices=False)

    # Effective rank (number of singular values > 1% of max)
    significant_svs = (S > 0.01 * S[0]).sum()

    # Entropy of normalized singular values (another measure of effective rank)
    S_normalized = S / S.sum()
    entropy = -np.sum(S_normalized * np.log(S_normalized + 1e-10))
    effective_rank_entropy = np.exp(entropy)

    return {
        'layer': layer_idx,
        'active_dimensions': int(active_dims),
        'total_dimensions': int(total_dims),
        'density_percent': float(density_pct),
        'threshold': float(threshold),
        'mean_activation': float(dim_means.mean()),
        'max_activation': float(dim_maxes.max()),
        'std_activation': float(dim_stds.mean()),
        'effective_rank_sv': int(significant_svs),
        'effective_rank_entropy': float(effective_rank_entropy),
        'singular_values': S[:20].tolist(),  # Top 20 SVs
    }


def analyze_all_layers(layer_activations: Dict) -> Dict:
    """
    Analyze density for all layers.

    Returns:
        Dictionary with per-layer metrics
    """
    print("\n" + "="*70)
    print("ANALYZING ACTIVATION DENSITY PER LAYER")
    print("="*70)

    results = {}

    for layer_idx in sorted(layer_activations.keys()):
        activations = layer_activations[layer_idx]

        density = analyze_layer_density(
            activations,
            layer_idx,
            threshold_percentile=10.0
        )

        results[f'layer_{layer_idx}'] = density

        print(f"\nLayer {layer_idx}:")
        print(f"  Active dimensions:   {density['active_dimensions']}/{density['total_dimensions']} ({density['density_percent']:.2f}%)")
        print(f"  Effective rank (SV): {density['effective_rank_sv']}")
        print(f"  Effective rank (H):  {density['effective_rank_entropy']:.1f}")
        print(f"  Mean activation:     {density['mean_activation']:.4f}")
        print(f"  Max activation:      {density['max_activation']:.4f}")

    return results


def compute_growth_statistics(density_results: Dict) -> Dict:
    """
    Test for exponential growth in activation density.

    Returns:
        Summary statistics and interpretation
    """
    print("\n" + "="*70)
    print("DENSITY GROWTH ANALYSIS")
    print("="*70)

    # Extract metrics by layer
    layers = []
    densities = []
    eff_ranks_sv = []
    eff_ranks_entropy = []

    for layer_idx in range(6):
        layer_data = density_results[f'layer_{layer_idx}']
        layers.append(layer_idx)
        densities.append(layer_data['density_percent'])
        eff_ranks_sv.append(layer_data['effective_rank_sv'])
        eff_ranks_entropy.append(layer_data['effective_rank_entropy'])

    layers = np.array(layers)
    densities = np.array(densities)
    eff_ranks_sv = np.array(eff_ranks_sv)
    eff_ranks_entropy = np.array(eff_ranks_entropy)

    # Fit linear trend
    density_trend = np.polyfit(layers, densities, 1)[0]
    rank_sv_trend = np.polyfit(layers, eff_ranks_sv, 1)[0]
    rank_entropy_trend = np.polyfit(layers, eff_ranks_entropy, 1)[0]

    # Fit exponential trend (log-linear)
    log_densities = np.log(densities + 1e-8)
    density_exp_rate = np.polyfit(layers, log_densities, 1)[0]

    # Growth ratios
    density_growth = densities[-1] / densities[0]
    rank_sv_growth = eff_ranks_sv[-1] / eff_ranks_sv[0]
    rank_entropy_growth = eff_ranks_entropy[-1] / eff_ranks_entropy[0]

    summary = {
        'density': {
            'values': densities.tolist(),
            'mean': float(densities.mean()),
            'std': float(densities.std()),
            'linear_trend': float(density_trend),
            'exponential_rate': float(density_exp_rate),
            'growth_ratio': float(density_growth),
        },
        'effective_rank_sv': {
            'values': eff_ranks_sv.tolist(),
            'mean': float(eff_ranks_sv.mean()),
            'std': float(eff_ranks_sv.std()),
            'linear_trend': float(rank_sv_trend),
            'growth_ratio': float(rank_sv_growth),
        },
        'effective_rank_entropy': {
            'values': eff_ranks_entropy.tolist(),
            'mean': float(eff_ranks_entropy.mean()),
            'std': float(eff_ranks_entropy.std()),
            'linear_trend': float(rank_entropy_trend),
            'growth_ratio': float(rank_entropy_growth),
        },
    }

    print("\nActivation Density Growth:")
    print(f"  L0 → L5: {densities[0]:.2f}% → {densities[-1]:.2f}%")
    print(f"  Growth ratio: {density_growth:.3f}x")
    print(f"  Linear trend: {density_trend:+.3f}% per layer")
    print(f"  Exponential rate: {density_exp_rate:+.3f}")

    print("\nEffective Rank Growth (singular values):")
    print(f"  L0 → L5: {eff_ranks_sv[0]} → {eff_ranks_sv[-1]}")
    print(f"  Growth ratio: {rank_sv_growth:.3f}x")
    print(f"  Linear trend: {rank_sv_trend:+.2f} dimensions per layer")

    print("\nEffective Rank Growth (entropy):")
    print(f"  L0 → L5: {eff_ranks_entropy[0]:.1f} → {eff_ranks_entropy[-1]:.1f}")
    print(f"  Growth ratio: {rank_entropy_growth:.3f}x")
    print(f"  Linear trend: {rank_entropy_trend:+.2f} dimensions per layer")

    # Interpretation
    print("\n" + "="*70)
    print("INTERPRETATION")
    print("="*70)

    if density_growth > 1.5:
        print("\n⚠️  Activation density increases by >1.5× from L0 to L5")
        print("    This suggests representational density IS growing with depth.")
        print("    Evidence FOR semantic overcrowding at higher layers.")
    elif density_growth > 1.1:
        print("\n✓ Moderate activation density increase (1.1-1.5×)")
        print("  Density grows but remains manageable.")
        print("  Partial support for density theory.")
    else:
        print("\n✓ Activation density remains relatively stable across layers")
        print("  No evidence of density explosion.")
        print("  AGAINST density overcrowding hypothesis.")

    # Effective rank interpretation
    if rank_entropy_growth > 1.3:
        print("\n✓ Effective dimensionality increases >1.3× from L0 to L5")
        print("  Deeper layers use more of the available capacity.")
        print("  Consistent with primitive analysis (60 → 175 primitives).")

    return summary


def main():
    """Main analysis function"""
    import argparse

    parser = argparse.ArgumentParser(description="Analyze activation density across layers")
    parser.add_argument(
        '--checkpoint',
        type=str,
        default='../runs/balanced_20251101_084732/checkpoint_iter_4999.pt',
        help='Path to model checkpoint'
    )
    parser.add_argument(
        '--output',
        type=str,
        default='../runs/balanced_20251101_084732/activation_density_analysis.json',
        help='Output path for results'
    )
    parser.add_argument(
        '--num-samples',
        type=int,
        default=1000,
        help='Number of random samples to collect'
    )

    args = parser.parse_args()

    checkpoint_path = Path(args.checkpoint)
    output_path = Path(args.output)

    # Load model
    model = load_model(checkpoint_path)

    # Sample activations
    layer_activations = sample_activations(model, n_samples=args.num_samples)

    # Analyze densities
    density_results = analyze_all_layers(layer_activations)

    # Compute summary statistics
    summary = compute_growth_statistics(density_results)

    # Combine results
    full_results = {
        'checkpoint': str(checkpoint_path),
        'model_config': {
            'n_layer': 6,
            'n_embd': 256,
            'n_head': 4,
        },
        'num_samples': args.num_samples,
        'layer_densities': density_results,
        'summary': summary,
    }

    # Save results
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, 'w') as f:
        json.dump(full_results, f, indent=2)

    print(f"\n✓ Results saved to {output_path}")
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
