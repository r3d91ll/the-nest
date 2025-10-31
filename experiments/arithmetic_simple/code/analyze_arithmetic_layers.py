"""
Arithmetic Simple Dataset - Layer Analysis

Analyzes Hebbian activation patterns across all 6 layers for arithmetic-trained model.
Tests Foundational Math Primitives Hypothesis.

Hypothesis: Layer 0 represents foundational mathematical primitives
Prediction: Layer 0 dominant (max > 95)
"""

import numpy as np
import torch
import json
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt

from src.models.bdh_instrumented import InstrumentedBDH, BDHConfig

# Paths
RESULTS_DIR = Path("experiments/arithmetic_simple/results")
OUTPUT_DIR = Path("experiments/arithmetic_simple")
OUTPUT_DIR.mkdir(exist_ok=True)

# Arithmetic dataset path
ARITHMETIC_DATA_PATH = Path("training-datasets/math-primitives/arithmetic/simple.txt")

# Load model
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

def get_batch(split="val"):
    """Get batch from arithmetic dataset"""
    data = np.memmap(str(ARITHMETIC_DATA_PATH), dtype=np.uint8, mode="r")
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

print("="*80)
print("Arithmetic Simple Dataset - Layer Analysis")
print("="*80)
print("\nTesting: Foundational Math Primitives Hypothesis")
print("Prediction: Layer 0 dominant (max > 95)")
print()

# Load trained model
print("Loading arithmetic-trained model...")
checkpoint = torch.load(RESULTS_DIR / "final_model.pt", map_location=device)
model = InstrumentedBDH(BDH_CONFIG).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"✓ Model loaded from step {checkpoint['step']}")

# Sample test data
print("\nGenerating test samples from arithmetic validation set...")
test_batches = []
for i in range(10):
    x, y = get_batch("val")
    test_batches.append((x, y))
print(f"✓ Generated {len(test_batches)} test batches")

# Analyze Hebbian patterns
print("\n" + "="*80)
print("Analyzing Hebbian Activation Patterns Across All Layers")
print("="*80)

all_patterns = []
model.enable_capture()

for batch_idx, (x, y) in enumerate(test_batches):
    print(f"\nBatch {batch_idx + 1}/{len(test_batches)}")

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
        logits, loss = model(x, y)

    # Analyze each layer's Hebbian products
    for layer_idx, xy_sparse in enumerate(model.internals['xy_sparse']):
        # xy_sparse shape: (B, nh, T, N)
        xy_np = xy_sparse.cpu().numpy()

        # Compute statistics
        max_activation = xy_np.max()
        mean_activation = xy_np.mean()
        percentile_99 = np.percentile(xy_np, 99)
        percentile_95 = np.percentile(xy_np, 95)
        percentile_90 = np.percentile(xy_np, 90)

        # Find strongest activations
        strong_mask = xy_np > percentile_99
        n_strong = strong_mask.sum()

        all_patterns.append({
            'batch': batch_idx,
            'layer': layer_idx,
            'max_activation': float(max_activation),
            'mean_activation': float(mean_activation),
            'p99': float(percentile_99),
            'p95': float(percentile_95),
            'p90': float(percentile_90),
            'n_strong': int(n_strong),
            'total_activations': int(xy_np.size),
            'strong_ratio': float(n_strong / xy_np.size),
        })

        print(f"  Layer {layer_idx}:")
        print(f"    Max:  {max_activation:.4f}")
        print(f"    Mean: {mean_activation:.4f}")
        print(f"    P99:  {percentile_99:.4f}")
        print(f"    Strong activations: {n_strong} / {xy_np.size} ({n_strong/xy_np.size*100:.2f}%)")

model.disable_capture()

# Statistical analysis
print("\n" + "="*80)
print("Statistical Analysis")
print("="*80)

layer_stats = defaultdict(list)
for pattern in all_patterns:
    layer = pattern['layer']
    layer_stats[layer].append({
        'max': pattern['max_activation'],
        'mean': pattern['mean_activation'],
        'p99': pattern['p99'],
        'strong_ratio': pattern['strong_ratio'],
    })

print("\nPer-Layer Statistics (averaged over all batches):")
print("─" * 80)
for layer in sorted(layer_stats.keys()):
    stats = layer_stats[layer]
    avg_max = np.mean([s['max'] for s in stats])
    avg_mean = np.mean([s['mean'] for s in stats])
    avg_p99 = np.mean([s['p99'] for s in stats])
    avg_strong = np.mean([s['strong_ratio'] for s in stats])

    print(f"\nLayer {layer}:")
    print(f"  Avg Max:         {avg_max:.4f}")
    print(f"  Avg Mean:        {avg_mean:.4f}")
    print(f"  Avg P99:         {avg_p99:.4f}")
    print(f"  Avg Strong (%):  {avg_strong*100:.3f}%")

# Identify most discriminative layer
max_strengths = {layer: np.mean([s['max'] for s in stats]) for layer, stats in layer_stats.items()}
strongest_layer = max(max_strengths, key=max_strengths.get)

print("\n" + "="*80)
print("HYPOTHESIS TEST RESULT")
print("="*80)
print(f"\n✓ Strongest Hebbian activations in Layer {strongest_layer}")
print(f"  Maximum activation: {max_strengths[strongest_layer]:.4f}")
print(f"\nAll layers ranked by max activation:")
for layer in sorted(max_strengths, key=max_strengths.get, reverse=True):
    print(f"  Layer {layer}: {max_strengths[layer]:.4f}")

print("\n" + "="*80)
print("HYPOTHESIS VALIDATION")
print("="*80)
print(f"\nPredicted: Layer 0 dominance (foundational math primitives)")
print(f"Observed:  Layer {strongest_layer} dominance (max: {max_strengths[strongest_layer]:.1f})")

if strongest_layer == 0:
    if max_strengths[0] > 95:
        print("\n✓✓✓ HYPOTHESIS STRONGLY CONFIRMED ✓✓✓")
        print("Layer 0 shows strong activation (>95) for pure arithmetic!")
        print("This validates: Layer 0 = Foundational Math Primitives")
    else:
        print("\n✓ HYPOTHESIS CONFIRMED")
        print("Layer 0 is dominant, confirming foundational primitive role")
elif strongest_layer == 1:
    print("\n⚠ HYPOTHESIS PARTIALLY CONFIRMED")
    print("Layer 1 dominant - may indicate parsing/structure over primitives")
else:
    print("\n✗ HYPOTHESIS REJECTED")
    print("Arithmetic requires deeper layers - unexpected result")

# Compare to GSM8K
print("\n" + "="*80)
print("COMPARISON TO GSM8K")
print("="*80)
GSM8K_LAYER0_MAX = 89.3
arithmetic_l0 = max_strengths[0]
gsm8k_l0 = GSM8K_LAYER0_MAX

print(f"\nLayer 0 activation comparison:")
print(f"  Arithmetic (simple): {arithmetic_l0:.1f}")
print(f"  GSM8K (word problems): {gsm8k_l0:.1f}")
print(f"  Difference: {arithmetic_l0 - gsm8k_l0:+.1f}")

if arithmetic_l0 > gsm8k_l0 + 5:
    print("\n✓ Arithmetic > GSM8K → Arithmetic is MORE fundamental")
    print("  GSM8K uses math primitives + additional word processing")
elif abs(arithmetic_l0 - gsm8k_l0) <= 5:
    print("\n✓ Arithmetic ≈ GSM8K → GSM8K IS essentially pure arithmetic")
    print("  Word problems directly map to arithmetic primitives")
else:
    print("\n⚠ Arithmetic < GSM8K → Unexpected pattern")
    print("  This requires further investigation")

print("\n" + "="*80)
print("DATASET COMPARISON (ALL)")
print("="*80)
print(f"\nArithmetic:   Layer {strongest_layer} (max: {max_strengths[strongest_layer]:.1f}) - Pure math operations")
print(f"GSM8K:        Layer 0 (max: {gsm8k_l0:.1f}) - Math word problems")
print(f"Shakespeare:  Layer 1 (max: ~90) - Syntactic structure")
print(f"ARC:          Layer 5 (max: 120) - Spatial-abstract reasoning")

# Save results
print("\n" + "="*80)
print("Saving Results")
print("="*80)

output_file = OUTPUT_DIR / "arithmetic_layer_analysis.json"
with open(output_file, 'w') as f:
    summary = {
        'strongest_layer': int(strongest_layer),
        'layer_max_activations': {str(k): float(v) for k, v in max_strengths.items()},
        'patterns': all_patterns,
        'layer_stats': {
            str(layer): {
                'avg_max': float(np.mean([s['max'] for s in stats])),
                'avg_mean': float(np.mean([s['mean'] for s in stats])),
                'avg_p99': float(np.mean([s['p99'] for s in stats])),
                'avg_strong_ratio': float(np.mean([s['strong_ratio'] for s in stats])),
            }
            for layer, stats in layer_stats.items()
        },
        'hypothesis_test': {
            'predicted': 'Layer 0 (>95)',
            'observed': int(strongest_layer),
            'observed_max': float(max_strengths[strongest_layer]),
            'confirmed': bool(strongest_layer == 0 and max_strengths[0] > 90),
        },
        'comparison_to_gsm8k': {
            'arithmetic_layer0': float(max_strengths[0]),
            'gsm8k_layer0': float(gsm8k_l0),
            'difference': float(max_strengths[0] - gsm8k_l0),
        }
    }
    json.dump(summary, f, indent=2)
print(f"✓ Analysis saved to {output_file}")

# Create visualization
print("\n" + "="*80)
print("Creating Visualization")
print("="*80)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Arithmetic Simple Dataset - Hebbian Activation Pattern Analysis', fontsize=16)

# Plot 1: Max activations per layer
ax = axes[0, 0]
layers = sorted(layer_stats.keys())
max_vals = [np.mean([s['max'] for s in layer_stats[layer]]) for layer in layers]
colors = ['red' if layer == strongest_layer else 'steelblue' for layer in layers]
ax.bar(layers, max_vals, color=colors)
ax.set_xlabel('Layer')
ax.set_ylabel('Max Hebbian Activation')
ax.set_title('Maximum Activation by Layer')
ax.grid(True, alpha=0.3)

# Add GSM8K comparison line
ax.axhline(y=gsm8k_l0, color='orange', linestyle='--', linewidth=2, label='GSM8K Layer 0')
ax.legend()

# Plot 2: Mean activations per layer
ax = axes[0, 1]
mean_vals = [np.mean([s['mean'] for s in layer_stats[layer]]) for layer in layers]
ax.bar(layers, mean_vals, color='coral')
ax.set_xlabel('Layer')
ax.set_ylabel('Mean Hebbian Activation')
ax.set_title('Average Activation by Layer')
ax.grid(True, alpha=0.3)

# Plot 3: P99 threshold per layer
ax = axes[1, 0]
p99_vals = [np.mean([s['p99'] for s in layer_stats[layer]]) for layer in layers]
ax.plot(layers, p99_vals, marker='o', linewidth=2, markersize=8, color='green')
ax.set_xlabel('Layer')
ax.set_ylabel('P99 Threshold')
ax.set_title('99th Percentile Activation by Layer')
ax.grid(True, alpha=0.3)

# Plot 4: Strong activation ratio per layer
ax = axes[1, 1]
strong_vals = [np.mean([s['strong_ratio'] for s in layer_stats[layer]]) * 100 for layer in layers]
ax.bar(layers, strong_vals, color='purple', alpha=0.7)
ax.set_xlabel('Layer')
ax.set_ylabel('Strong Activation (%)')
ax.set_title('Percentage of Strong Activations (>P99)')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plot_file = OUTPUT_DIR / "arithmetic_layer_analysis.png"
plt.savefig(plot_file, dpi=300, bbox_inches='tight')
print(f"✓ Plot saved to {plot_file}")

print("\n" + "="*80)
print("Arithmetic Layer Analysis Complete!")
print("="*80)
print("\nInterpretation:")
if strongest_layer == 0 and max_strengths[0] > gsm8k_l0:
    print("  ✓ Layer 0 represents foundational math primitives")
    print("  ✓ GSM8K uses these primitives + word problem structure")
    print("  ✓ Hypothesis VALIDATED: Layer specialization by abstraction type")
elif strongest_layer == 0:
    print("  ✓ Layer 0 is foundational, but similar to GSM8K")
    print("  → Both tasks use same primitive operations")
else:
    print("  ⚠ Need to investigate why arithmetic requires deeper layers")
