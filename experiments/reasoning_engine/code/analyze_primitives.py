#!/usr/bin/env python3
"""
Analyze learned primitives (effective dimensions) at each layer

This script determines how many distinct representational primitives
the model has learned, to inform optimal architecture scaling.
"""

import sys
import torch
import torch.nn as nn
import numpy as np
from pathlib import Path
from sklearn.decomposition import PCA
from collections import defaultdict

sys.path.insert(0, '../../..')
sys.path.insert(0, '.')

from bdh import BDHConfig
from src.models.bdh_instrumented import InstrumentedBDH

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load model
checkpoint_path = "../runs/balanced_20251101_084732/checkpoint_iter_4999.pt"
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
print("✓ Model loaded")

# Load diverse data to get representative activations
print("\nLoading test data from multiple domains...")
DATA_DIR = Path("../data/processed")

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

# Sample activations
print("\nSampling activations across diverse inputs...")
BLOCK_SIZE = 256
N_SAMPLES = 1000  # Number of random samples

model.enable_capture()
layer_activations = defaultdict(list)

with torch.no_grad():
    tokens = list(combined_text.encode('utf-8', errors='ignore'))

    for i in range(N_SAMPLES):
        # Random position
        max_start = len(tokens) - BLOCK_SIZE - 1
        if max_start <= 0:
            continue

        start = np.random.randint(0, max_start)
        x = tokens[start:start + BLOCK_SIZE]
        x_tensor = torch.tensor([x], dtype=torch.long, device=device)

        # Forward pass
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
            # Flatten to [seq * embd] to get all neuron activations
            activations = layer_output[0].cpu().numpy()  # [256, 256]
            layer_activations[layer_idx].append(activations)

        if (i + 1) % 200 == 0:
            print(f"  Sampled {i+1}/{N_SAMPLES}...", end='\r')

print(f"\n✓ Collected {N_SAMPLES} samples across {len(layer_activations)} layers")

# Analyze effective dimensionality using PCA
print("\n" + "=" * 70)
print("PRIMITIVE ANALYSIS: Effective Dimensions per Layer")
print("=" * 70)

results = {}

for layer_idx in sorted(layer_activations.keys()):
    # Stack all samples
    activations_list = layer_activations[layer_idx]

    # Each element is [seq=256, embd=256], we have N samples
    # Stack to [N, 256, 256] then reshape to [N*256, 256]
    activations = np.stack(activations_list, axis=0)  # [N_samples, seq, embd]

    # Debug: print actual shape
    print(f"\nLayer {layer_idx} - Debug:")
    print(f"  List length: {len(activations_list)}")
    print(f"  First element shape: {activations_list[0].shape}")
    print(f"  Stacked array shape: {activations.shape}")
    print(f"  Number of dimensions: {len(activations.shape)}")

    # Reshape to [samples * seq, embd] to get all activation vectors
    if len(activations.shape) == 3:
        n_samples, seq_len, embd_dim = activations.shape
    elif len(activations.shape) == 4:
        # Handle unexpected 4D case
        activations = activations.reshape(-1, activations.shape[-2], activations.shape[-1])
        n_samples, seq_len, embd_dim = activations.shape
    else:
        raise ValueError(f"Unexpected shape: {activations.shape}")

    activation_vectors = activations.reshape(-1, embd_dim)  # [N*256, 256]

    print(f"\nLayer {layer_idx}:")
    print(f"  Input shape: {activations.shape} → {activation_vectors.shape}")

    # PCA to determine effective dimensionality
    pca = PCA()
    pca.fit(activation_vectors)

    explained_variance = pca.explained_variance_ratio_
    cumulative_variance = np.cumsum(explained_variance)

    # Find number of components needed for different variance thresholds
    dims_90 = np.argmax(cumulative_variance >= 0.90) + 1
    dims_95 = np.argmax(cumulative_variance >= 0.95) + 1
    dims_99 = np.argmax(cumulative_variance >= 0.99) + 1

    # Effective rank (participation ratio)
    # This is a better measure than just counting components
    effective_rank = np.exp(-np.sum(explained_variance * np.log(explained_variance + 1e-10)))

    # Intrinsic dimensionality (MLE estimate)
    # Using the variance distribution
    singular_values = pca.singular_values_
    intrinsic_dim = len([s for s in singular_values if s > 0.01 * singular_values[0]])

    results[layer_idx] = {
        'dims_90': int(dims_90),
        'dims_95': int(dims_95),
        'dims_99': int(dims_99),
        'effective_rank': float(effective_rank),
        'intrinsic_dim': int(intrinsic_dim),
        'total_variance_in_top_k': {
            64: float(cumulative_variance[63]) if len(cumulative_variance) > 63 else 1.0,
            128: float(cumulative_variance[127]) if len(cumulative_variance) > 127 else 1.0,
            192: float(cumulative_variance[191]) if len(cumulative_variance) > 191 else 1.0,
        }
    }

    print(f"  Primitives (90% variance): {dims_90}")
    print(f"  Primitives (95% variance): {dims_95}")
    print(f"  Primitives (99% variance): {dims_99}")
    print(f"  Effective Rank: {effective_rank:.1f}")
    print(f"  Intrinsic Dimensionality: {intrinsic_dim}")
    print(f"  Variance captured by top 64 dims: {results[layer_idx]['total_variance_in_top_k'][64]:.3f}")
    print(f"  Variance captured by top 128 dims: {results[layer_idx]['total_variance_in_top_k'][128]:.3f}")

# Summary and recommendations
print("\n" + "=" * 70)
print("ARCHITECTURE SCALING RECOMMENDATIONS")
print("=" * 70)

# Average across layers
avg_primitives_90 = np.mean([r['dims_90'] for r in results.values()])
avg_primitives_95 = np.mean([r['dims_95'] for r in results.values()])
avg_effective_rank = np.mean([r['effective_rank'] for r in results.values()])

print(f"\n📊 Current Architecture (256 neurons/layer):")
print(f"  Average primitives needed (90% var): {avg_primitives_90:.1f}")
print(f"  Average primitives needed (95% var): {avg_primitives_95:.1f}")
print(f"  Average effective rank: {avg_effective_rank:.1f}")

print(f"\n🎯 Capacity Analysis:")
if avg_primitives_95 > 256:
    print(f"  ⚠️  UNDERCOMPLETE: {avg_primitives_95:.0f} primitives > 256 neurons")
    print(f"  → Network is cramming too many concepts into limited space")
    print(f"  → Information bottleneck may be hurting performance")
elif avg_primitives_95 < 200:
    print(f"  ✓ OVERCOMPLETE: {avg_primitives_95:.0f} primitives < 256 neurons")
    print(f"  → Network has spare capacity")
    print(f"  → Could potentially reduce size or is learning efficiently")
else:
    print(f"  ✓ WELL-MATCHED: {avg_primitives_95:.0f} ≈ 256 neurons")
    print(f"  → Good balance between capacity and representation")

print(f"\n🚀 Scaling Recommendations for 12-layer model:")

# Recommend size based on effective rank + headroom
recommended_size = int(np.ceil(avg_effective_rank * 1.5 / 64) * 64)  # Round to nearest 64

print(f"\n  Option 1: Conservative (match current utilization)")
print(f"    Neurons/layer: {recommended_size}")
print(f"    Rationale: 1.5x effective rank for headroom")
print(f"    Total params: ~{12 * recommended_size * recommended_size * 2 / 1e6:.1f}M")

print(f"\n  Option 2: Moderate (provide growth room)")
print(f"    Neurons/layer: 384")
print(f"    Rationale: 1.5x current size, room for deeper primitives")
print(f"    Total params: ~{12 * 384 * 384 * 2 / 1e6:.1f}M")

print(f"\n  Option 3: Aggressive (maximize capacity)")
print(f"    Neurons/layer: 512")
print(f"    Rationale: 2x current size, handle complex compositions")
print(f"    Total params: ~{12 * 512 * 512 * 2 / 1e6:.1f}M")

print(f"\n💡 Key Insight:")
print(f"  If Layer 0 has {results[0]['dims_95']} primitives, it should have")
print(f"  AT LEAST {results[0]['dims_95']} neurons to avoid forced compression.")
print(f"  Current: 256 neurons {'✓ sufficient' if results[0]['dims_95'] <= 256 else '⚠️ insufficient'}")

# Per-layer recommendations
print(f"\n📋 Per-Layer Primitive Counts:")
print(f"  {'Layer':<8} {'Primitives (95%)':<20} {'Recommended Size':<20} {'Current'}")
print("  " + "-" * 70)

for layer_idx in sorted(results.keys()):
    prims = results[layer_idx]['dims_95']
    recommended = max(256, int(np.ceil(prims * 1.2 / 64) * 64))  # 20% headroom, round to 64
    status = "✓" if prims <= 256 else "⚠️ NEEDS MORE"
    print(f"  Layer {layer_idx:<2}  {prims:<20} {recommended:<20} 256 {status}")

print("\n" + "=" * 70)
print("💾 Saving results...")

import json
output_path = Path("../runs/balanced_20251101_084732/primitive_analysis.json")
with open(output_path, 'w') as f:
    json.dump({
        'layer_primitives': {f'layer_{k}': v for k, v in results.items()},
        'averages': {
            'primitives_90': float(avg_primitives_90),
            'primitives_95': float(avg_primitives_95),
            'effective_rank': float(avg_effective_rank),
        },
        'recommendations': {
            'conservative': recommended_size,
            'moderate': 384,
            'aggressive': 512,
        },
        'analysis_params': {
            'n_samples': N_SAMPLES,
            'block_size': BLOCK_SIZE,
            'current_embd': 256,
            'current_layers': 6,
        }
    }, f, indent=2)

print(f"✓ Results saved to: {output_path}")
print("\n" + "=" * 70)
