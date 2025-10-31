"""
Conveyance Framework Analysis on BDH Checkpoints

Computes:
1. D_eff (Effective Dimensionality) via PCA
2. β (Collapse Indicator) via pairwise distances
3. Temporal evolution across checkpoints

Critical validation before MemGPT integration.
"""

import numpy as np
import json
from pathlib import Path
from sklearn.decomposition import PCA
from scipy.spatial.distance import pdist
import matplotlib.pyplot as plt
from typing import Dict, List, Tuple

# Checkpoint paths
CHECKPOINTS = [200, 400, 600, 800, 1000]
RESULTS_DIR = Path("results")


def compute_effective_dimensionality(matrix: np.ndarray, variance_threshold: float = 0.90) -> Dict:
    """
    Compute effective dimensionality via PCA.

    Args:
        matrix: Weight matrix (samples × features)
        variance_threshold: Cumulative variance threshold (default 90%)

    Returns:
        Dict with D_eff, explained variance, eigenvalues
    """
    # Ensure 2D matrix
    if matrix.ndim > 2:
        original_shape = matrix.shape
        matrix = matrix.reshape(-1, matrix.shape[-1])
        print(f"  Reshaped from {original_shape} to {matrix.shape}")

    n_samples, n_features = matrix.shape
    print(f"  Matrix: {n_samples} samples × {n_features} features")

    # PCA
    pca = PCA()
    pca.fit(matrix)

    # Compute D_eff
    cumsum = np.cumsum(pca.explained_variance_ratio_)
    D_eff = int(np.sum(cumsum < variance_threshold)) + 1

    # Also compute at 95% for comparison
    D_eff_95 = int(np.sum(cumsum < 0.95)) + 1

    return {
        'D_eff_90': D_eff,
        'D_eff_95': D_eff_95,
        'total_dims': n_features,
        'D_eff_ratio_90': D_eff / n_features,
        'D_eff_ratio_95': D_eff_95 / n_features,
        'explained_variance_ratio': pca.explained_variance_ratio_.tolist()[:20],  # Top 20
        'cumulative_variance': cumsum.tolist()[:20],
    }


def compute_collapse_indicator(matrix: np.ndarray, sample_size: int = 5000) -> Dict:
    """
    Compute β (collapse indicator) via pairwise distance statistics.

    β = std(distances) / mean(distances)
    Lower is better (less collapse, more structure)

    Args:
        matrix: Weight matrix (samples × features)
        sample_size: Subsample for computational efficiency

    Returns:
        Dict with β, mean/std distances
    """
    # Ensure 2D
    if matrix.ndim > 2:
        matrix = matrix.reshape(-1, matrix.shape[-1])

    # Subsample if too large
    n_samples = matrix.shape[0]
    if n_samples > sample_size:
        indices = np.random.choice(n_samples, sample_size, replace=False)
        matrix = matrix[indices]
        print(f"  Subsampled {sample_size}/{n_samples} for β computation")

    # Compute pairwise distances
    print(f"  Computing pairwise distances on {matrix.shape[0]} samples...")
    distances = pdist(matrix, metric='euclidean')

    mean_dist = np.mean(distances)
    std_dist = np.std(distances)
    beta = std_dist / mean_dist

    return {
        'beta': float(beta),
        'mean_distance': float(mean_dist),
        'std_distance': float(std_dist),
        'n_samples': int(matrix.shape[0]),
    }


def analyze_checkpoint(checkpoint_path: Path) -> Dict:
    """
    Analyze a single checkpoint.

    Returns:
        Dict with D_eff, β for encoder, decoder, encoder_v
    """
    print(f"\nAnalyzing {checkpoint_path}...")

    # Load synapse matrices (handle final checkpoint)
    if (checkpoint_path / "synapses.npz").exists():
        synapse_file = checkpoint_path / "synapses.npz"
    elif (checkpoint_path / "final_synapses.npz").exists():
        synapse_file = checkpoint_path / "final_synapses.npz"
    else:
        raise FileNotFoundError(f"No synapses file found in {checkpoint_path}")

    synapses = np.load(synapse_file)

    results = {}

    # Analyze encoder (nh, D, N) → Query/Key projections
    print("  Encoder (Q/K projections):")
    encoder = synapses['encoder']
    print(f"    Original shape: {encoder.shape}")
    encoder_flat = encoder.reshape(-1, encoder.shape[1])  # (nh*N, D)

    results['encoder'] = {
        'D_eff': compute_effective_dimensionality(encoder_flat),
        'beta': compute_collapse_indicator(encoder_flat),
    }

    # Analyze decoder (nh*N, D) → MLP output
    print("  Decoder (MLP output):")
    decoder = synapses['decoder']
    print(f"    Original shape: {decoder.shape}")

    results['decoder'] = {
        'D_eff': compute_effective_dimensionality(decoder),
        'beta': compute_collapse_indicator(decoder),
    }

    # Analyze encoder_v (nh, D, N) → Value projections
    print("  Encoder V (Value projections):")
    encoder_v = synapses['encoder_v']
    print(f"    Original shape: {encoder_v.shape}")
    encoder_v_flat = encoder_v.reshape(-1, encoder_v.shape[1])

    results['encoder_v'] = {
        'D_eff': compute_effective_dimensionality(encoder_v_flat),
        'beta': compute_collapse_indicator(encoder_v_flat),
    }

    # Load sparsity stats
    if (checkpoint_path / "sparsity.json").exists():
        with open(checkpoint_path / "sparsity.json") as f:
            results['sparsity'] = json.load(f)

    return results


def analyze_all_checkpoints() -> Dict:
    """
    Analyze all checkpoints and compute temporal evolution.
    """
    all_results = {}

    for step in CHECKPOINTS:
        if step == 1000:
            checkpoint_path = RESULTS_DIR
            synapse_file = RESULTS_DIR / "final_synapses.npz"
        else:
            checkpoint_path = RESULTS_DIR / f"checkpoint_{step}"
            synapse_file = checkpoint_path / "synapses.npz"

        if not checkpoint_path.exists():
            print(f"Warning: {checkpoint_path} not found, skipping")
            continue

        # Check for synapses.npz
        if not synapse_file.exists():
            print(f"Warning: {synapse_file} not found, skipping")
            continue

        all_results[f"step_{step}"] = analyze_checkpoint(checkpoint_path if step != 1000 else RESULTS_DIR)

    return all_results


def create_evolution_plots(results: Dict):
    """
    Create plots showing D_eff and β evolution across training.
    """
    steps = sorted([int(k.split('_')[1]) for k in results.keys()])

    # Extract metrics
    metrics = {
        'encoder': {'D_eff_90': [], 'D_eff_95': [], 'beta': [], 'sparsity': []},
        'decoder': {'D_eff_90': [], 'D_eff_95': [], 'beta': [], 'sparsity': []},
        'encoder_v': {'D_eff_90': [], 'D_eff_95': [], 'beta': [], 'sparsity': []},
    }

    for step in steps:
        key = f"step_{step}"
        for matrix_name in ['encoder', 'decoder', 'encoder_v']:
            metrics[matrix_name]['D_eff_90'].append(
                results[key][matrix_name]['D_eff']['D_eff_90']
            )
            metrics[matrix_name]['D_eff_95'].append(
                results[key][matrix_name]['D_eff']['D_eff_95']
            )
            metrics[matrix_name]['beta'].append(
                results[key][matrix_name]['beta']['beta']
            )

            # Overall sparsity
            if 'sparsity' in results[key]:
                metrics[matrix_name]['sparsity'].append(
                    results[key]['sparsity'].get('overall_sparsity', 0)
                )

    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Conveyance Framework Metrics: BDH Training Evolution', fontsize=16)

    # Plot 1: D_eff evolution (90% variance)
    ax = axes[0, 0]
    for matrix_name in ['encoder', 'decoder', 'encoder_v']:
        ax.plot(steps, metrics[matrix_name]['D_eff_90'], marker='o', label=matrix_name)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('D_eff (90% variance)')
    ax.set_title('Effective Dimensionality Evolution')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 2: β evolution
    ax = axes[0, 1]
    for matrix_name in ['encoder', 'decoder', 'encoder_v']:
        ax.plot(steps, metrics[matrix_name]['beta'], marker='s', label=matrix_name)
    ax.axhline(y=2.0, color='r', linestyle='--', label='Target β < 2.0')
    ax.set_xlabel('Training Step')
    ax.set_ylabel('β (Collapse Indicator)')
    ax.set_title('Dimensional Collapse Evolution (lower is better)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 3: D_eff ratio (normalized)
    ax = axes[1, 0]
    for matrix_name in ['encoder', 'decoder', 'encoder_v']:
        D_eff_ratios = [d/256 for d in metrics[matrix_name]['D_eff_90']]
        ax.plot(steps, D_eff_ratios, marker='o', label=matrix_name)
    ax.set_xlabel('Training Step')
    ax.set_ylabel('D_eff / Total Dims (ratio)')
    ax.set_title('Dimensionality Ratio (target: ≥0.08 for 256-dim)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 4: Sparsity evolution
    ax = axes[1, 1]
    if metrics['encoder']['sparsity']:
        ax.plot(steps, metrics['encoder']['sparsity'], marker='o', color='blue')
        ax.axhline(y=0.05, color='r', linestyle='--', label='Paper target (5%)')
        ax.set_xlabel('Training Step')
        ax.set_ylabel('Overall Activation Sparsity')
        ax.set_title('Sparsity Evolution (target: ~5%)')
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / 'conveyance_evolution.png', dpi=300, bbox_inches='tight')
    print(f"\nPlot saved to {RESULTS_DIR / 'conveyance_evolution.png'}")

    return fig


def print_summary_table(results: Dict):
    """
    Print a summary table of key metrics.
    """
    print("\n" + "="*80)
    print("CONVEYANCE FRAMEWORK ANALYSIS SUMMARY")
    print("="*80)

    steps = sorted([int(k.split('_')[1]) for k in results.keys()])

    for step in steps:
        key = f"step_{step}"
        print(f"\n{'─'*80}")
        print(f"STEP {step}")
        print(f"{'─'*80}")

        for matrix_name in ['encoder', 'decoder', 'encoder_v']:
            D_eff = results[key][matrix_name]['D_eff']['D_eff_90']
            D_eff_ratio = results[key][matrix_name]['D_eff']['D_eff_ratio_90']
            beta = results[key][matrix_name]['beta']['beta']

            print(f"\n{matrix_name.upper()}:")
            print(f"  D_eff (90%):  {D_eff:3d} / 256  ({D_eff_ratio:.3f} ratio)")
            print(f"  β:            {beta:.4f}  {'✓ GOOD' if beta < 2.0 else '⚠ HIGH'}")

        if 'sparsity' in results[key]:
            overall = results[key]['sparsity'].get('overall_sparsity', 0)
            hebbian = results[key]['sparsity'].get('layer_0_hebbian_sparsity', 0)
            print(f"\nSPARSITY:")
            print(f"  Overall:      {overall:.3f}  (target: ~0.05)")
            print(f"  Hebbian:      {hebbian:.3f}")

    print("\n" + "="*80)


if __name__ == "__main__":
    print("="*80)
    print("BDH Conveyance Framework Analysis")
    print("="*80)
    print("\nAnalyzing checkpoints:", CHECKPOINTS)

    # Analyze all checkpoints
    results = analyze_all_checkpoints()

    # Save results
    output_file = RESULTS_DIR / "conveyance_analysis.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to {output_file}")

    # Print summary
    print_summary_table(results)

    # Create evolution plots
    create_evolution_plots(results)

    print("\n" + "="*80)
    print("ANALYSIS COMPLETE")
    print("="*80)
    print("\nKey Questions:")
    print("1. Does D_eff increase during training? (indicates structure learning)")
    print("2. Does β decrease during training? (indicates less collapse)")
    print("3. Are we converging to paper's targets?")
    print("   - Sparsity: ~5%")
    print("   - D_eff: ≥20 for 256-dim (ratio ≥0.08)")
    print("   - β: <2.0")
    print("\nDecision: Extended training vs MemGPT integration based on these results.")
