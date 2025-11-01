"""
Visualization script for Unified Layer Activation Analysis

Generates publication-quality figures comparing layer activation patterns
across all benchmarks (Shakespeare, ARC, MATH)
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set publication-quality style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Load analysis results
results_path = Path("experiments/unified_analysis/unified_layer_analysis.json")
with open(results_path, 'r') as f:
    results = json.load(f)

# Output directory
output_dir = Path("experiments/unified_analysis/figures")
output_dir.mkdir(exist_ok=True)

print("="*80)
print("GENERATING UNIFIED ANALYSIS VISUALIZATIONS")
print("="*80)

# Extract data
benchmarks = []
benchmark_names = []
layer_data = {
    'max_activation': [],
    'mean_activation': [],
    'sparsity': [],
    'hebbian_sparsity': [],
}

for result in results:
    if 'error' in result:
        continue

    benchmarks.append(result['benchmark'])
    benchmark_names.append(result['name'])

    # Extract layer-wise data
    max_acts = []
    mean_acts = []
    sparsities = []
    hebbian = []

    for layer_idx in range(6):
        max_acts.append(result['stats'].get(f'layer_{layer_idx}_max_activation', 0))
        mean_acts.append(result['stats'].get(f'layer_{layer_idx}_mean_activation', 0))
        sparsities.append(result['stats'].get(f'layer_{layer_idx}_sparsity', 0))
        hebbian.append(result['stats'].get(f'layer_{layer_idx}_hebbian_sparsity', 0))

    layer_data['max_activation'].append(max_acts)
    layer_data['mean_activation'].append(mean_acts)
    layer_data['sparsity'].append(sparsities)
    layer_data['hebbian_sparsity'].append(hebbian)

# Convert to numpy arrays
for key in layer_data:
    layer_data[key] = np.array(layer_data[key])

num_benchmarks = len(benchmarks)
num_layers = 6

# Color scheme
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']

# ============================================================================
# Figure 1: Layer Activation Heatmap (Max Activation)
# ============================================================================
print("\nCreating Figure 1: Layer Activation Heatmap...")

fig, ax = plt.subplots(figsize=(12, 6))

im = ax.imshow(layer_data['max_activation'], cmap='YlOrRd', aspect='auto')

# Labels
ax.set_xticks(np.arange(num_layers))
ax.set_yticks(np.arange(num_benchmarks))
ax.set_xticklabels([f'Layer {i}' for i in range(num_layers)])
ax.set_yticklabels(benchmark_names)

# Annotate cells with values
for i in range(num_benchmarks):
    for j in range(num_layers):
        text = ax.text(j, i, f'{layer_data["max_activation"][i, j]:.1f}',
                      ha="center", va="center", color="black", fontsize=10)

# Colorbar
cbar = plt.colorbar(im, ax=ax)
cbar.set_label('Max Activation', rotation=270, labelpad=20)

ax.set_title('Layer-wise Max Activation Across Benchmarks', fontsize=14, fontweight='bold')
ax.set_xlabel('Layer', fontsize=12)
ax.set_ylabel('Benchmark', fontsize=12)

plt.tight_layout()
plt.savefig(output_dir / '1_layer_activation_heatmap.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ Saved: 1_layer_activation_heatmap.png")

# ============================================================================
# Figure 2: Layer Activation Progression (Line Plot)
# ============================================================================
print("Creating Figure 2: Layer Activation Progression...")

fig, ax = plt.subplots(figsize=(12, 7))

for i, name in enumerate(benchmark_names):
    ax.plot(range(num_layers), layer_data['max_activation'][i],
            marker='o', linewidth=2.5, markersize=8,
            label=name, color=colors[i])

    # Mark dominant layer
    dominant_layer = results[i]['dominant_layer']
    if dominant_layer is not None:
        ax.scatter(dominant_layer, layer_data['max_activation'][i, dominant_layer],
                  s=200, marker='*', color=colors[i], edgecolors='black', linewidths=2,
                  zorder=5)

ax.set_xlabel('Layer', fontsize=12)
ax.set_ylabel('Max Activation', fontsize=12)
ax.set_title('Layer-wise Max Activation Progression', fontsize=14, fontweight='bold')
ax.set_xticks(range(num_layers))
ax.set_xticklabels([f'Layer {i}' for i in range(num_layers)])
ax.legend(fontsize=10, loc='best')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / '2_activation_progression.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ Saved: 2_activation_progression.png")

# ============================================================================
# Figure 3: Dominant Layer Comparison (Bar Chart)
# ============================================================================
print("Creating Figure 3: Dominant Layer Comparison...")

fig, ax = plt.subplots(figsize=(10, 6))

dominant_layers = [r['dominant_layer'] for r in results if 'error' not in r]
max_activations = [r['max_activation'] for r in results if 'error' not in r]

x_pos = np.arange(len(benchmark_names))
bars = ax.bar(x_pos, max_activations, color=colors[:len(benchmark_names)], alpha=0.7, edgecolor='black')

# Annotate with dominant layer
for i, (bar, layer) in enumerate(zip(bars, dominant_layers)):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height + 0.5,
            f'Layer {layer}',
            ha='center', va='bottom', fontsize=11, fontweight='bold')

ax.set_ylabel('Max Activation', fontsize=12)
ax.set_title('Dominant Layer by Benchmark', fontsize=14, fontweight='bold')
ax.set_xticks(x_pos)
ax.set_xticklabels(benchmark_names, rotation=15, ha='right')
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(output_dir / '3_dominant_layer_comparison.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ Saved: 3_dominant_layer_comparison.png")

# ============================================================================
# Figure 4: Sparsity Patterns
# ============================================================================
print("Creating Figure 4: Sparsity Patterns...")

fig, ax = plt.subplots(figsize=(12, 7))

for i, name in enumerate(benchmark_names):
    ax.plot(range(num_layers), layer_data['sparsity'][i],
            marker='s', linewidth=2.5, markersize=8,
            label=name, color=colors[i])

ax.set_xlabel('Layer', fontsize=12)
ax.set_ylabel('Sparsity (fraction active)', fontsize=12)
ax.set_title('Layer-wise Sparsity Patterns', fontsize=14, fontweight='bold')
ax.set_xticks(range(num_layers))
ax.set_xticklabels([f'Layer {i}' for i in range(num_layers)])
ax.legend(fontsize=10, loc='best')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / '4_sparsity_patterns.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ Saved: 4_sparsity_patterns.png")

# ============================================================================
# Figure 5: Mean Activation Patterns
# ============================================================================
print("Creating Figure 5: Mean Activation Patterns...")

fig, ax = plt.subplots(figsize=(12, 7))

for i, name in enumerate(benchmark_names):
    ax.plot(range(num_layers), layer_data['mean_activation'][i],
            marker='D', linewidth=2.5, markersize=8,
            label=name, color=colors[i])

ax.set_xlabel('Layer', fontsize=12)
ax.set_ylabel('Mean Activation', fontsize=12)
ax.set_title('Layer-wise Mean Activation', fontsize=14, fontweight='bold')
ax.set_xticks(range(num_layers))
ax.set_xticklabels([f'Layer {i}' for i in range(num_layers)])
ax.legend(fontsize=10, loc='best')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / '5_mean_activation.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ Saved: 5_mean_activation.png")

# ============================================================================
# Figure 6: Hebbian Strengthening Patterns
# ============================================================================
print("Creating Figure 6: Hebbian Strengthening Patterns...")

fig, ax = plt.subplots(figsize=(12, 7))

for i, name in enumerate(benchmark_names):
    ax.plot(range(num_layers), layer_data['hebbian_sparsity'][i],
            marker='^', linewidth=2.5, markersize=8,
            label=name, color=colors[i])

ax.set_xlabel('Layer', fontsize=12)
ax.set_ylabel('Hebbian Sparsity', fontsize=12)
ax.set_title('Layer-wise Hebbian Strengthening (xy_sparse)', fontsize=14, fontweight='bold')
ax.set_xticks(range(num_layers))
ax.set_xticklabels([f'Layer {i}' for i in range(num_layers)])
ax.legend(fontsize=10, loc='best')
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / '6_hebbian_patterns.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ Saved: 6_hebbian_patterns.png")

# ============================================================================
# Figure 7: Summary Dashboard (2x3 grid)
# ============================================================================
print("Creating Figure 7: Summary Dashboard...")

fig = plt.figure(figsize=(18, 12))
gs = fig.add_gridspec(2, 3, hspace=0.3, wspace=0.3)

# 1. Heatmap (top-left)
ax1 = fig.add_subplot(gs[0, 0])
im = ax1.imshow(layer_data['max_activation'], cmap='YlOrRd', aspect='auto')
ax1.set_xticks(np.arange(num_layers))
ax1.set_yticks(np.arange(num_benchmarks))
ax1.set_xticklabels([f'L{i}' for i in range(num_layers)])
ax1.set_yticklabels([name.split('(')[0].strip() for name in benchmark_names], fontsize=9)
ax1.set_title('Max Activation Heatmap', fontweight='bold')
plt.colorbar(im, ax=ax1)

# 2. Activation Progression (top-middle)
ax2 = fig.add_subplot(gs[0, 1])
for i, name in enumerate(benchmark_names):
    ax2.plot(range(num_layers), layer_data['max_activation'][i],
            marker='o', label=name.split('(')[0].strip(), color=colors[i])
ax2.set_xlabel('Layer')
ax2.set_ylabel('Max Activation')
ax2.set_title('Activation Progression', fontweight='bold')
ax2.legend(fontsize=8)
ax2.grid(True, alpha=0.3)

# 3. Dominant Layers (top-right)
ax3 = fig.add_subplot(gs[0, 2])
dominant_layers = [r['dominant_layer'] for r in results if 'error' not in r]
max_activations = [r['max_activation'] for r in results if 'error' not in r]
short_names = [name.split('(')[0].strip() for name in benchmark_names]
bars = ax3.bar(range(len(short_names)), max_activations, color=colors[:len(short_names)], alpha=0.7)
for i, (bar, layer) in enumerate(zip(bars, dominant_layers)):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height + 0.3,
            f'L{layer}', ha='center', va='bottom', fontsize=9, fontweight='bold')
ax3.set_xticks(range(len(short_names)))
ax3.set_xticklabels(short_names, rotation=15, ha='right', fontsize=9)
ax3.set_ylabel('Max Activation')
ax3.set_title('Dominant Layer', fontweight='bold')
ax3.grid(True, alpha=0.3, axis='y')

# 4. Sparsity (bottom-left)
ax4 = fig.add_subplot(gs[1, 0])
for i, name in enumerate(benchmark_names):
    ax4.plot(range(num_layers), layer_data['sparsity'][i],
            marker='s', label=name.split('(')[0].strip(), color=colors[i])
ax4.set_xlabel('Layer')
ax4.set_ylabel('Sparsity')
ax4.set_title('Sparsity Patterns', fontweight='bold')
ax4.legend(fontsize=8)
ax4.grid(True, alpha=0.3)

# 5. Mean Activation (bottom-middle)
ax5 = fig.add_subplot(gs[1, 1])
for i, name in enumerate(benchmark_names):
    ax5.plot(range(num_layers), layer_data['mean_activation'][i],
            marker='D', label=name.split('(')[0].strip(), color=colors[i])
ax5.set_xlabel('Layer')
ax5.set_ylabel('Mean Activation')
ax5.set_title('Mean Activation', fontweight='bold')
ax5.legend(fontsize=8)
ax5.grid(True, alpha=0.3)

# 6. Hebbian (bottom-right)
ax6 = fig.add_subplot(gs[1, 2])
for i, name in enumerate(benchmark_names):
    ax6.plot(range(num_layers), layer_data['hebbian_sparsity'][i],
            marker='^', label=name.split('(')[0].strip(), color=colors[i])
ax6.set_xlabel('Layer')
ax6.set_ylabel('Hebbian Sparsity')
ax6.set_title('Hebbian Strengthening', fontweight='bold')
ax6.legend(fontsize=8)
ax6.grid(True, alpha=0.3)

fig.suptitle('Unified Layer Activation Analysis - Summary Dashboard',
             fontsize=16, fontweight='bold', y=0.98)

plt.savefig(output_dir / '7_summary_dashboard.png', dpi=300, bbox_inches='tight')
plt.close()
print(f"  ✓ Saved: 7_summary_dashboard.png")

# ============================================================================
# Summary
# ============================================================================
print("\n" + "="*80)
print("VISUALIZATION COMPLETE")
print("="*80)
print(f"\n✓ All figures saved to: {output_dir}")
print(f"\nGenerated figures:")
print(f"  1. Layer Activation Heatmap")
print(f"  2. Activation Progression (line plot)")
print(f"  3. Dominant Layer Comparison (bar chart)")
print(f"  4. Sparsity Patterns")
print(f"  5. Mean Activation Patterns")
print(f"  6. Hebbian Strengthening Patterns")
print(f"  7. Summary Dashboard (2x3 grid)")
print("\n" + "="*80)
