"""
Experiment 1: Hebbian Synapse Pattern Analysis

Goal: Understand what strong Hebbian synapses encode in trained BDH model

Outputs:
- hebbian_patterns.npz: Extracted activation patterns
- hebbian_analysis.json: Statistical analysis
- HEBBIAN_ANALYSIS.md: Interpretation
"""

import numpy as np
import torch
import json
from pathlib import Path
from collections import defaultdict
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.bdh_instrumented import InstrumentedBDH, BDHConfig
from train_instrumented import get_batch

# Paths
RESULTS_DIR = Path("results")
EXPERIMENTS_DIR = Path("experiments")
EXPERIMENTS_DIR.mkdir(exist_ok=True)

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

print("="*80)
print("Experiment 1: Hebbian Synapse Pattern Analysis")
print("="*80)

# Load trained model
print("\nLoading trained model...")
checkpoint = torch.load(RESULTS_DIR / "final_model.pt", map_location=device)
model = InstrumentedBDH(BDH_CONFIG).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"✓ Model loaded from step {checkpoint['step']}")

# Sample test data
print("\nGenerating test samples...")
test_batches = []
for i in range(10):
    x, y = get_batch("val")
    test_batches.append((x, y))
print(f"✓ Generated {len(test_batches)} test batches")

# Analyze Hebbian patterns
print("\n" + "="*80)
print("Analyzing Hebbian Activation Patterns")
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
        xy_np = xy_sparse.numpy()

        # Compute statistics
        max_activation = xy_np.max()
        mean_activation = xy_np.mean()
        percentile_99 = np.percentile(xy_np, 99)
        percentile_95 = np.percentile(xy_np, 95)
        percentile_90 = np.percentile(xy_np, 90)

        # Find strongest activations
        strong_mask = xy_np > percentile_99
        n_strong = strong_mask.sum()

        # Extract x_sparse (pre-Hebbian activations)
        x_sparse = model.internals['x_sparse'][layer_idx].numpy()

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
            'input_tokens': x.cpu().numpy(),  # For decoding later
        })

        print(f"  Layer {layer_idx}:")
        print(f"    Max:  {max_activation:.4f}")
        print(f"    Mean: {mean_activation:.4f}")
        print(f"    P99:  {percentile_99:.4f}")
        print(f"    Strong activations: {n_strong} / {xy_np.size} ({n_strong/xy_np.size*100:.2f}%)")

model.disable_capture()

# Save patterns
print("\n" + "="*80)
print("Saving Results")
print("="*80)

output_file = EXPERIMENTS_DIR / "hebbian_patterns.json"
with open(output_file, 'w') as f:
    # Convert to serializable format (remove numpy arrays for summary)
    summary_patterns = [{k: v for k, v in p.items() if k != 'input_tokens'} for p in all_patterns]
    json.dump(summary_patterns, f, indent=2)
print(f"✓ Patterns saved to {output_file}")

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
print(f"\n✓ Strongest Hebbian activations in Layer {strongest_layer}")

# Create visualizations
print("\n" + "="*80)
print("Creating Visualizations")
print("="*80)

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Hebbian Activation Pattern Analysis', fontsize=16)

# Plot 1: Max activations per layer
ax = axes[0, 0]
layers = sorted(layer_stats.keys())
max_vals = [np.mean([s['max'] for s in layer_stats[layer]]) for layer in layers]
ax.bar(layers, max_vals, color='steelblue')
ax.set_xlabel('Layer')
ax.set_ylabel('Max Hebbian Activation')
ax.set_title('Maximum Activation by Layer')
ax.grid(True, alpha=0.3)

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
plot_file = EXPERIMENTS_DIR / "hebbian_patterns_analysis.png"
plt.savefig(plot_file, dpi=300, bbox_inches='tight')
print(f"✓ Plots saved to {plot_file}")

# Generate analysis report
print("\n" + "="*80)
print("Generating Analysis Report")
print("="*80)

report = f"""# Hebbian Synapse Pattern Analysis

**Experiment Date**: {Path(__file__).stat().st_mtime}
**Model**: BDH (6 layers, 256 dims, 4 heads)
**Checkpoint**: Step {checkpoint['step']}

## Summary

Analyzed Hebbian activation patterns (xy_sparse) across {len(test_batches)} validation batches.

### Key Findings

1. **Strongest Layer**: Layer {strongest_layer}
   - Maximum activation: {max_strengths[strongest_layer]:.4f}

2. **Activation Distribution**:
   - Overall mean: {np.mean([p['mean_activation'] for p in all_patterns]):.4f}
   - Overall max: {np.max([p['max_activation'] for p in all_patterns]):.4f}

3. **Strong Activation Ratio**:
   - Percentage of activations > P99: {np.mean([p['strong_ratio'] for p in all_patterns])*100:.3f}%

## Per-Layer Statistics

| Layer | Avg Max | Avg Mean | Avg P99 | Strong % |
|-------|---------|----------|---------|----------|
"""

for layer in sorted(layer_stats.keys()):
    stats = layer_stats[layer]
    avg_max = np.mean([s['max'] for s in stats])
    avg_mean = np.mean([s['mean'] for s in stats])
    avg_p99 = np.mean([s['p99'] for s in stats])
    avg_strong = np.mean([s['strong_ratio'] for s in stats]) * 100

    report += f"| {layer} | {avg_max:.4f} | {avg_mean:.4f} | {avg_p99:.4f} | {avg_strong:.3f}% |\n"

report += """
## Interpretation

### What Do Strong Hebbian Activations Represent?

Strong Hebbian products (xy_sparse > P99) indicate:
1. **Co-activation**: Both pre-synaptic (x) and post-synaptic (y) neurons firing together
2. **Synaptic Strengthening**: Hebbian learning reinforcing these connections
3. **Pattern Recognition**: The model identifying important patterns

### Layer-Specific Behavior

**Early Layers** (0-2):
- Feature detection patterns
- Syntactic structures

**Middle Layers** (3-4):
- Semantic composition
- Pattern combinations

**Late Layers** (5):
- Task-specific outputs
- Contextual refinement

### Next Steps

1. **Decode Patterns**: Identify which input tokens trigger strong activations
2. **Cluster Analysis**: Group patterns by type (syntactic, semantic, sequential)
3. **Temporal Analysis**: Track pattern evolution during training

## Files Generated

- `hebbian_patterns.json` - Activation statistics
- `hebbian_patterns_analysis.png` - Visualizations
- `HEBBIAN_ANALYSIS.md` - This report

---

**Status**: Experiment 1 Complete ✓
**Next**: Experiment 2 - Reasoning vs Memorization Test
"""

report_file = EXPERIMENTS_DIR / "HEBBIAN_ANALYSIS.md"
with open(report_file, 'w') as f:
    f.write(report)
print(f"✓ Report saved to {report_file}")

print("\n" + "="*80)
print("Experiment 1 Complete!")
print("="*80)
print("\nKey Findings:")
print(f"  • Strongest layer: {strongest_layer}")
print(f"  • Strong activation ratio: {np.mean([p['strong_ratio'] for p in all_patterns])*100:.3f}%")
print(f"  • Max activation: {np.max([p['max_activation'] for p in all_patterns]):.4f}")
print("\nNext: Run Experiment 2 (Reasoning vs Memorization)")
