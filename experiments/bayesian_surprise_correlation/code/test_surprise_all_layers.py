"""
Test Bayesian Surprise Correlation Across ALL Layers

User's Question: "is bayesian surprise always happen with neuron activations?"

This script tests whether the correlation between Hebbian activations and
per-token loss (Bayesian surprise) is:
- Universal across all layers
- Specific to certain layers (e.g., Layer 1 for Shakespeare, Layer 5 for ARC)
- Or absent entirely

Method:
1. For each layer (0-5):
   - Extract all xy_sparse activations
   - Compute per-token loss (Bayesian surprise proxy)
   - Measure correlation (Pearson, Spearman)
   - Test significance
2. Compare results across layers and datasets

Expected Outcomes:
- If universal: All layers show strong correlation
- If layer-specific: Only dominant layers correlate
- If absent: No layers show significant correlation
"""

import numpy as np
import torch
import json
from pathlib import Path
from scipy.stats import pearsonr, spearmanr, ttest_ind
from collections import defaultdict

from src.models.bdh_instrumented import InstrumentedBDH, BDHConfig

# Configuration
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BDH_CONFIG = BDHConfig(
    n_layer=6,
    n_embd=256,
    dropout=0.1,
    n_head=4,
    mlp_internal_dim_multiplier=128,
    vocab_size=256,
)

BLOCK_SIZE = 256
BATCH_SIZE = 32

def get_batch_shakespeare():
    """Load batch from Shakespeare dataset"""
    data = np.memmap("input.txt", dtype=np.uint8, mode="r")
    data = data[int(0.9 * len(data)):]  # Validation set
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([torch.from_numpy((data[i : i + BLOCK_SIZE]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i + 1 : i + 1 + BLOCK_SIZE]).astype(np.int64)) for i in ix])
    if torch.cuda.is_available():
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x, y

def get_batch_arc():
    """Load batch from ARC dataset"""
    data = np.memmap("training-datasets/arc/train.txt", dtype=np.uint8, mode="r")
    data = data[int(0.9 * len(data)):]  # Validation set
    ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
    x = torch.stack([torch.from_numpy((data[i : i + BLOCK_SIZE]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i + 1 : i + 1 + BLOCK_SIZE]).astype(np.int64)) for i in ix])
    if torch.cuda.is_available():
        x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
    return x, y

def compute_per_token_loss(logits, targets):
    """
    Compute per-token cross-entropy loss (Bayesian surprise proxy)

    Returns:
        losses: (B, T) - loss at each position
    """
    B, T, V = logits.shape
    logits_flat = logits.view(-1, V)
    targets_flat = targets.view(-1)
    losses = torch.nn.functional.cross_entropy(
        logits_flat,
        targets_flat,
        reduction='none'
    )
    return losses.view(B, T)

def test_layer_surprise_correlation(model, get_batch_fn, num_batches=10):
    """
    Test correlation between Hebbian activations and Bayesian surprise
    for all layers.

    Returns:
        layer_correlations: dict with stats per layer
    """
    layer_data = defaultdict(lambda: {
        'activations': [],
        'losses': [],
    })

    model.enable_capture()

    for batch_idx in range(num_batches):
        x, y = get_batch_fn()

        # Clear previous captures
        model.internals = {
            'x_sparse': [],
            'xy_sparse': [],
            'embeddings': [],
            'layer_outputs': [],
            'synapse_usage': [],
        }

        # Forward pass
        with torch.no_grad():
            logits, _ = model(x, y)

        # Compute per-token loss
        per_token_loss = compute_per_token_loss(logits, y).cpu().numpy()

        # Extract Hebbian activations for each layer
        for layer_idx, xy_sparse in enumerate(model.internals['xy_sparse']):
            # xy_sparse shape: (B, nh, T, N)
            xy_np = xy_sparse.cpu().numpy()

            # Compute max activation per position (across heads and neurons)
            # Shape: (B, T)
            max_act_per_position = xy_np.max(axis=(1, 3))

            # Also compute mean activation per position
            mean_act_per_position = xy_np.mean(axis=(1, 3))

            # Store data
            layer_data[layer_idx]['activations'].extend(max_act_per_position.flatten())
            layer_data[layer_idx]['losses'].extend(per_token_loss.flatten())
            layer_data[layer_idx]['mean_activations'] = layer_data[layer_idx].get('mean_activations', [])
            layer_data[layer_idx]['mean_activations'].extend(mean_act_per_position.flatten())

    model.disable_capture()

    # Compute correlations for each layer
    results = {}
    for layer_idx in sorted(layer_data.keys()):
        activations = np.array(layer_data[layer_idx]['activations'])
        losses = np.array(layer_data[layer_idx]['losses'])
        mean_acts = np.array(layer_data[layer_idx]['mean_activations'])

        # Pearson correlation (max activation)
        pearson_r, pearson_p = pearsonr(activations, losses)

        # Spearman correlation (max activation)
        spearman_r, spearman_p = spearmanr(activations, losses)

        # Pearson correlation (mean activation)
        pearson_r_mean, pearson_p_mean = pearsonr(mean_acts, losses)

        # Fire vs no-fire analysis (using P95 threshold)
        threshold = np.percentile(activations, 95)
        fire_mask = activations > threshold
        no_fire_mask = activations < threshold / 10  # Very low activation

        fire_losses = losses[fire_mask]
        no_fire_losses = losses[no_fire_mask]

        # T-test
        if len(fire_losses) > 0 and len(no_fire_losses) > 0:
            t_stat, t_p = ttest_ind(fire_losses, no_fire_losses)
            loss_ratio = fire_losses.mean() / no_fire_losses.mean() if no_fire_losses.mean() > 0 else 0
        else:
            t_stat, t_p, loss_ratio = 0, 1.0, 0

        results[layer_idx] = {
            'pearson_r': float(pearson_r),
            'pearson_p': float(pearson_p),
            'spearman_r': float(spearman_r),
            'spearman_p': float(spearman_p),
            'pearson_r_mean': float(pearson_r_mean),
            'pearson_p_mean': float(pearson_p_mean),
            'fire_loss_mean': float(fire_losses.mean()) if len(fire_losses) > 0 else 0,
            'no_fire_loss_mean': float(no_fire_losses.mean()) if len(no_fire_losses) > 0 else 0,
            'loss_ratio': float(loss_ratio),
            't_statistic': float(t_stat),
            't_p_value': float(t_p),
            'n_samples': int(len(activations)),
            'n_fire': int(len(fire_losses)),
            'n_no_fire': int(len(no_fire_losses)),
        }

    return results

def main():
    print("="*80)
    print("Bayesian Surprise Correlation - ALL LAYERS")
    print("="*80)
    print("\nQuestion: Is Bayesian surprise correlation universal or layer-specific?")
    print()

    # Test Shakespeare
    print("\n" + "="*80)
    print("Testing SHAKESPEARE Dataset")
    print("="*80)

    print("\nLoading Shakespeare model...")
    checkpoint = torch.load("results/final_model.pt", map_location=device)
    model = InstrumentedBDH(BDH_CONFIG).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"✓ Model loaded from step {checkpoint['step']}")

    print("\nTesting correlation across all layers...")
    shakespeare_results = test_layer_surprise_correlation(model, get_batch_shakespeare)

    print("\nShakespeare Results:")
    print("─" * 80)
    print(f"{'Layer':<8} {'Pearson r':<12} {'p-value':<12} {'Loss Ratio':<12} {'Significant?':<15}")
    print("─" * 80)
    for layer in sorted(shakespeare_results.keys()):
        r = shakespeare_results[layer]
        significant = "✓ YES" if r['pearson_p'] < 0.01 and r['t_p_value'] < 0.01 else "✗ NO"
        print(f"{layer:<8} {r['pearson_r']:<12.4f} {r['pearson_p']:<12.2e} {r['loss_ratio']:<12.4f} {significant:<15}")

    # Test ARC
    print("\n" + "="*80)
    print("Testing ARC Dataset")
    print("="*80)

    print("\nLoading ARC model...")
    checkpoint = torch.load("results_arc/final_model.pt", map_location=device)
    model = InstrumentedBDH(BDH_CONFIG).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"✓ Model loaded from step {checkpoint['step']}")

    print("\nTesting correlation across all layers...")
    arc_results = test_layer_surprise_correlation(model, get_batch_arc)

    print("\nARC Results:")
    print("─" * 80)
    print(f"{'Layer':<8} {'Pearson r':<12} {'p-value':<12} {'Loss Ratio':<12} {'Significant?':<15}")
    print("─" * 80)
    for layer in sorted(arc_results.keys()):
        r = arc_results[layer]
        significant = "✓ YES" if r['pearson_p'] < 0.01 and r['t_p_value'] < 0.01 else "✗ NO"
        print(f"{layer:<8} {r['pearson_r']:<12.4f} {r['pearson_p']:<12.2e} {r['loss_ratio']:<12.4f} {significant:<15}")

    # Comparison
    print("\n" + "="*80)
    print("COMPARISON & CONCLUSION")
    print("="*80)

    # Find layers with strongest correlations
    shake_strongest = max(shakespeare_results.items(), key=lambda x: x[1]['pearson_r'])
    arc_strongest = max(arc_results.items(), key=lambda x: x[1]['pearson_r'])

    print(f"\nStrongest Correlation:")
    print(f"  Shakespeare: Layer {shake_strongest[0]} (r = {shake_strongest[1]['pearson_r']:.4f})")
    print(f"  ARC:         Layer {arc_strongest[0]} (r = {arc_strongest[1]['pearson_r']:.4f})")

    # Check if correlation matches dominant Hebbian layer
    print(f"\nDoes Bayesian surprise match dominant Hebbian layer?")
    print(f"  Shakespeare: Layer 1 (dominant Hebbian) vs Layer {shake_strongest[0]} (strongest surprise)")
    if shake_strongest[0] == 1:
        print(f"    ✓ MATCH - Bayesian surprise aligns with Hebbian dominance")
    else:
        print(f"    ✗ MISMATCH - Surprise correlation elsewhere")

    print(f"  ARC:         Layer 5 (dominant Hebbian) vs Layer {arc_strongest[0]} (strongest surprise)")
    if arc_strongest[0] == 5:
        print(f"    ✓ MATCH - Bayesian surprise aligns with Hebbian dominance")
    else:
        print(f"    ✗ MISMATCH - Surprise correlation elsewhere")

    # Universal vs layer-specific
    shake_significant_layers = [l for l, r in shakespeare_results.items() if r['pearson_p'] < 0.01]
    arc_significant_layers = [l for l, r in arc_results.items() if r['pearson_p'] < 0.01]

    print(f"\nCorrelation Pattern:")
    print(f"  Shakespeare: {len(shake_significant_layers)}/6 layers significant")
    print(f"    Layers: {shake_significant_layers}")
    print(f"  ARC:         {len(arc_significant_layers)}/6 layers significant")
    print(f"    Layers: {arc_significant_layers}")

    if len(shake_significant_layers) >= 5 and len(arc_significant_layers) >= 5:
        conclusion = "✓ UNIVERSAL - Bayesian surprise correlates across all/most layers"
    elif len(shake_significant_layers) <= 2 and len(arc_significant_layers) <= 2:
        conclusion = "✓ LAYER-SPECIFIC - Only dominant layers show correlation"
    else:
        conclusion = "✓ PARTIAL - Some layers correlate, pattern varies by dataset"

    print(f"\nConclusion: {conclusion}")

    # Save results
    output = {
        'shakespeare': shakespeare_results,
        'arc': arc_results,
        'summary': {
            'shakespeare_strongest_layer': int(shake_strongest[0]),
            'arc_strongest_layer': int(arc_strongest[0]),
            'shakespeare_significant_layers': shake_significant_layers,
            'arc_significant_layers': arc_significant_layers,
            'conclusion': conclusion,
        }
    }

    output_file = Path("experiments/surprise_all_layers.json")
    with open(output_file, 'w') as f:
        json.dump(output, f, indent=2)
    print(f"\n✓ Results saved to {output_file}")

if __name__ == "__main__":
    main()
