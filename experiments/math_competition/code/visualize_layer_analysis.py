"""
Generate Comprehensive Visualizations for Layer Activation Analysis

Creates publication-ready figures showing:
1. Layer activation heatmap across models
2. Neuron concentration patterns
3. Sparsity comparison
4. Hypothesis test visualization
5. Top neuron activity distribution
"""

import json
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.patches import Rectangle

# Set publication style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Load analysis results
analysis_dir = Path("experiments/math_competition/layer_analysis")
output_dir = Path("experiments/math_competition/figures/layer_analysis")
output_dir.mkdir(parents=True, exist_ok=True)

print("Loading analysis results...")
summary_file = analysis_dir / "summary.json"

if not summary_file.exists():
    print(f"✗ Summary file not found: {summary_file}")
    print("Run analyze_math_layers_optimized.py first")
    exit(1)

with open(summary_file, 'r') as f:
    summary = json.load(f)

results = summary['results']
models_analyzed = summary['models_analyzed']

print(f"✓ Loaded results for {len(models_analyzed)} models")
print(f"  Models: {', '.join(models_analyzed)}")
print()

# Model display names
MODEL_NAMES = {
    '2k_plastic': '2K Plastic\n(74%)',
    '2k_reward': '2K + Reward\n(84.7%)',
    'convergence_reward': 'Conv + Reward\n(84.3%)',
}

# Extract data for visualization
num_layers = 6
num_models = len(models_analyzed)

# Figure 1: Layer Activation Heatmap
print("Creating Figure 1: Layer Activation Heatmap...")
fig1, ax1 = plt.subplots(figsize=(10, 6))

# Create activation matrix
activation_matrix = np.zeros((num_models, num_layers))
for i, model in enumerate(models_analyzed):
    for layer in range(num_layers):
        activation_matrix[i, layer] = results[model]['layers'][f'layer_{layer}']['mean_activation']

# Plot heatmap
im = ax1.imshow(activation_matrix, cmap='YlOrRd', aspect='auto')
ax1.set_xticks(range(num_layers))
ax1.set_xticklabels([f'Layer {i}' for i in range(num_layers)])
ax1.set_yticks(range(num_models))
ax1.set_yticklabels([MODEL_NAMES[m] for m in models_analyzed])
ax1.set_xlabel('Layer', fontsize=12, fontweight='bold')
ax1.set_ylabel('Model', fontsize=12, fontweight='bold')
ax1.set_title('Mean Activation Magnitude Across Layers', fontsize=14, fontweight='bold', pad=20)

# Add colorbar
cbar = plt.colorbar(im, ax=ax1)
cbar.set_label('Mean Activation', fontsize=11)

# Add value labels
for i in range(num_models):
    for j in range(num_layers):
        text = ax1.text(j, i, f'{activation_matrix[i, j]:.3f}',
                       ha="center", va="center", color="black" if activation_matrix[i, j] < 0.005 else "white",
                       fontsize=9, fontweight='bold')

plt.tight_layout()
plt.savefig(output_dir / '1_layer_activation_heatmap.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: 1_layer_activation_heatmap.png")

# Figure 2: Neuron Concentration Comparison
print("Creating Figure 2: Neuron Concentration Patterns...")
fig2, ax2 = plt.subplots(figsize=(12, 6))

x = np.arange(num_layers)
width = 0.25

for i, model in enumerate(models_analyzed):
    concentrations = [results[model]['layers'][f'layer_{layer}']['neuron_concentration']
                     for layer in range(num_layers)]
    ax2.bar(x + i * width, concentrations, width, label=MODEL_NAMES[model], alpha=0.8)

ax2.set_xlabel('Layer', fontsize=12, fontweight='bold')
ax2.set_ylabel('Neuron Concentration (max/mean)', fontsize=12, fontweight='bold')
ax2.set_title('Neuron Specialization Across Layers', fontsize=14, fontweight='bold', pad=20)
ax2.set_xticks(x + width)
ax2.set_xticklabels([f'L{i}' for i in range(num_layers)])
ax2.legend(fontsize=10, loc='upper right')
ax2.grid(axis='y', alpha=0.3)

# Add horizontal line for reference
ax2.axhline(y=10, color='red', linestyle='--', alpha=0.5, label='High Specialization (10x)')

plt.tight_layout()
plt.savefig(output_dir / '2_neuron_concentration.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: 2_neuron_concentration.png")

# Figure 3: Sparsity Patterns
print("Creating Figure 3: Activation Sparsity...")
fig3, ax3 = plt.subplots(figsize=(12, 6))

for i, model in enumerate(models_analyzed):
    sparsity_values = [results[model]['layers'][f'layer_{layer}']['sparsity']
                      for layer in range(num_layers)]
    ax3.plot(range(num_layers), sparsity_values, marker='o', linewidth=2,
             markersize=8, label=MODEL_NAMES[model], alpha=0.8)

ax3.set_xlabel('Layer', fontsize=12, fontweight='bold')
ax3.set_ylabel('Sparsity (fraction near-zero)', fontsize=12, fontweight='bold')
ax3.set_title('Activation Sparsity Across Layers', fontsize=14, fontweight='bold', pad=20)
ax3.set_xticks(range(num_layers))
ax3.set_xticklabels([f'Layer {i}' for i in range(num_layers)])
ax3.legend(fontsize=10, loc='best')
ax3.grid(True, alpha=0.3)
ax3.set_ylim([0, 1])

plt.tight_layout()
plt.savefig(output_dir / '3_sparsity_patterns.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: 3_sparsity_patterns.png")

# Figure 4: Hypothesis Test Visualization
print("Creating Figure 4: Primitive Hypothesis Test...")
fig4, axes = plt.subplots(1, num_models, figsize=(15, 5))
if num_models == 1:
    axes = [axes]

for idx, model in enumerate(models_analyzed):
    ax = axes[idx]
    hyp_test = results[model]['hypothesis_test']

    most_active = hyp_test['most_active_layer']
    primitive = hyp_test['hypothesized_primitive_layer']

    # Get concentrations for all layers
    concentrations = [results[model]['layers'][f'layer_{layer}']['neuron_concentration']
                     for layer in range(num_layers)]

    # Plot bars
    colors = ['lightblue'] * num_layers
    colors[most_active] = 'red'
    colors[primitive] = 'green'

    bars = ax.bar(range(num_layers), concentrations, color=colors, alpha=0.7, edgecolor='black')

    # Add labels
    ax.set_xlabel('Layer', fontsize=11, fontweight='bold')
    ax.set_ylabel('Neuron Concentration', fontsize=11, fontweight='bold')
    ax.set_title(f"{MODEL_NAMES[model]}\n{'✓ Supports' if hyp_test['supports_hypothesis'] else '✗ Contradicts'} Hypothesis",
                fontsize=12, fontweight='bold', pad=15)
    ax.set_xticks(range(num_layers))
    ax.set_xticklabels([f'L{i}' for i in range(num_layers)])
    ax.grid(axis='y', alpha=0.3)

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor='red', alpha=0.7, label=f'Most Active (L{most_active})'),
                      Patch(facecolor='green', alpha=0.7, label=f'Primitive (L{primitive})'),
                      Patch(facecolor='lightblue', alpha=0.7, label='Other Layers')]
    ax.legend(handles=legend_elements, fontsize=8, loc='upper right')

plt.suptitle('Primitive Layer Hypothesis Test: Layer N-1 Should Show Higher Concentration',
            fontsize=14, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig(output_dir / '4_hypothesis_test.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: 4_hypothesis_test.png")

# Figure 5: Activation Distribution (Mean vs Std)
print("Creating Figure 5: Activation Statistics...")
fig5, (ax5a, ax5b) = plt.subplots(1, 2, figsize=(14, 6))

# Mean activation
for model in models_analyzed:
    means = [results[model]['layers'][f'layer_{layer}']['mean_activation']
            for layer in range(num_layers)]
    ax5a.plot(range(num_layers), means, marker='o', linewidth=2,
             markersize=8, label=MODEL_NAMES[model], alpha=0.8)

ax5a.set_xlabel('Layer', fontsize=12, fontweight='bold')
ax5a.set_ylabel('Mean Activation', fontsize=12, fontweight='bold')
ax5a.set_title('Mean Activation Magnitude', fontsize=13, fontweight='bold', pad=15)
ax5a.set_xticks(range(num_layers))
ax5a.set_xticklabels([f'L{i}' for i in range(num_layers)])
ax5a.legend(fontsize=10)
ax5a.grid(True, alpha=0.3)

# Std activation
for model in models_analyzed:
    stds = [results[model]['layers'][f'layer_{layer}']['std_activation']
           for layer in range(num_layers)]
    ax5b.plot(range(num_layers), stds, marker='s', linewidth=2,
             markersize=8, label=MODEL_NAMES[model], alpha=0.8)

ax5b.set_xlabel('Layer', fontsize=12, fontweight='bold')
ax5b.set_ylabel('Std Activation', fontsize=12, fontweight='bold')
ax5b.set_title('Activation Variability (Std Dev)', fontsize=13, fontweight='bold', pad=15)
ax5b.set_xticks(range(num_layers))
ax5b.set_xticklabels([f'L{i}' for i in range(num_layers)])
ax5b.legend(fontsize=10)
ax5b.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(output_dir / '5_activation_statistics.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: 5_activation_statistics.png")

# Figure 6: Top Neuron Activity Distribution
print("Creating Figure 6: Top Neuron Distribution...")
fig6, axes6 = plt.subplots(2, 3, figsize=(16, 10))
axes6 = axes6.flatten()

for layer_idx in range(num_layers):
    ax = axes6[layer_idx]

    for model in models_analyzed:
        top_neurons = results[model]['layers'][f'layer_{layer_idx}']['top_neurons']
        if top_neurons:
            neurons, counts = zip(*top_neurons[:10])  # Top 10
            x_pos = np.arange(len(neurons))
            ax.bar(x_pos + models_analyzed.index(model) * 0.25, counts, 0.25,
                  label=MODEL_NAMES[model], alpha=0.7)

    ax.set_xlabel('Neuron Index (Top 10)', fontsize=10, fontweight='bold')
    ax.set_ylabel('Firing Frequency', fontsize=10, fontweight='bold')
    ax.set_title(f'Layer {layer_idx} - Top Active Neurons', fontsize=11, fontweight='bold')
    if layer_idx == 0:
        ax.legend(fontsize=8, loc='upper right')
    ax.grid(axis='y', alpha=0.3)

plt.suptitle('Most Frequently Activated Neurons per Layer', fontsize=14, fontweight='bold', y=0.995)
plt.tight_layout()
plt.savefig(output_dir / '6_top_neuron_distribution.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: 6_top_neuron_distribution.png")

# Figure 7: Comprehensive Summary Dashboard
print("Creating Figure 7: Summary Dashboard...")
fig7 = plt.figure(figsize=(16, 12))
gs = fig7.add_gridspec(3, 3, hspace=0.3, wspace=0.3)

# Subplot 1: Activation heatmap (compact)
ax7_1 = fig7.add_subplot(gs[0, :2])
im = ax7_1.imshow(activation_matrix, cmap='YlOrRd', aspect='auto')
ax7_1.set_xticks(range(num_layers))
ax7_1.set_xticklabels([f'L{i}' for i in range(num_layers)])
ax7_1.set_yticks(range(num_models))
ax7_1.set_yticklabels([MODEL_NAMES[m] for m in models_analyzed], fontsize=9)
ax7_1.set_title('Mean Activation Heatmap', fontsize=11, fontweight='bold')
plt.colorbar(im, ax=ax7_1, fraction=0.046, pad=0.04)

# Subplot 2: Hypothesis summary
ax7_2 = fig7.add_subplot(gs[0, 2])
ax7_2.axis('off')
hypothesis_text = "Hypothesis Test Summary\n" + "="*30 + "\n\n"
for model in models_analyzed:
    hyp = results[model]['hypothesis_test']
    status = "✓" if hyp['supports_hypothesis'] else "✗"
    hypothesis_text += f"{MODEL_NAMES[model].replace(chr(10), ' ')}:\n"
    hypothesis_text += f"  {status} L{hyp['most_active_layer']} → L{hyp['hypothesized_primitive_layer']}\n"
    hypothesis_text += f"  Conc: {hyp['primitive_concentration']:.1f}x\n\n"
ax7_2.text(0.1, 0.9, hypothesis_text, transform=ax7_2.transAxes,
          fontsize=9, verticalalignment='top', fontfamily='monospace')

# Subplot 3: Concentration trends
ax7_3 = fig7.add_subplot(gs[1, :])
for model in models_analyzed:
    conc = [results[model]['layers'][f'layer_{l}']['neuron_concentration'] for l in range(num_layers)]
    ax7_3.plot(range(num_layers), conc, marker='o', linewidth=2.5, markersize=8,
              label=MODEL_NAMES[model], alpha=0.8)
ax7_3.set_xlabel('Layer', fontsize=11, fontweight='bold')
ax7_3.set_ylabel('Neuron Concentration', fontsize=11, fontweight='bold')
ax7_3.set_title('Neuron Specialization Trends', fontsize=11, fontweight='bold')
ax7_3.legend(fontsize=9)
ax7_3.grid(True, alpha=0.3)

# Subplot 4: Sparsity
ax7_4 = fig7.add_subplot(gs[2, 0])
for model in models_analyzed:
    sp = [results[model]['layers'][f'layer_{l}']['sparsity'] for l in range(num_layers)]
    ax7_4.plot(range(num_layers), sp, marker='s', linewidth=2, markersize=6,
              label=MODEL_NAMES[model].replace('\n', ' '), alpha=0.8)
ax7_4.set_xlabel('Layer', fontsize=10, fontweight='bold')
ax7_4.set_ylabel('Sparsity', fontsize=10, fontweight='bold')
ax7_4.set_title('Activation Sparsity', fontsize=11, fontweight='bold')
ax7_4.grid(True, alpha=0.3)

# Subplot 5: Mean activation
ax7_5 = fig7.add_subplot(gs[2, 1])
for model in models_analyzed:
    means = [results[model]['layers'][f'layer_{l}']['mean_activation'] for l in range(num_layers)]
    ax7_5.plot(range(num_layers), means, marker='o', linewidth=2, markersize=6,
              label=MODEL_NAMES[model].replace('\n', ' '), alpha=0.8)
ax7_5.set_xlabel('Layer', fontsize=10, fontweight='bold')
ax7_5.set_ylabel('Mean Activation', fontsize=10, fontweight='bold')
ax7_5.set_title('Average Activation Magnitude', fontsize=11, fontweight='bold')
ax7_5.grid(True, alpha=0.3)

# Subplot 6: Active neurons
ax7_6 = fig7.add_subplot(gs[2, 2])
x_pos = np.arange(num_layers)
width = 0.25
for i, model in enumerate(models_analyzed):
    active = [results[model]['layers'][f'layer_{l}']['num_active_neurons'] for l in range(num_layers)]
    ax7_6.bar(x_pos + i * width, active, width, label=MODEL_NAMES[model].replace('\n', ' '), alpha=0.7)
ax7_6.set_xlabel('Layer', fontsize=10, fontweight='bold')
ax7_6.set_ylabel('# Active Neurons', fontsize=10, fontweight='bold')
ax7_6.set_title('Active Neuron Count', fontsize=11, fontweight='bold')
ax7_6.set_xticks(x_pos + width)
ax7_6.set_xticklabels([f'L{i}' for i in range(num_layers)])
ax7_6.grid(axis='y', alpha=0.3)

plt.suptitle('Neuron Activity Analysis - Comprehensive Summary Dashboard',
            fontsize=15, fontweight='bold', y=0.995)
plt.savefig(output_dir / '7_summary_dashboard.png', dpi=300, bbox_inches='tight')
print(f"  ✓ Saved: 7_summary_dashboard.png")

print()
print("="*80)
print("✓ All visualizations generated successfully!")
print(f"  Output directory: {output_dir}")
print("="*80)
print()
print("Generated figures:")
print("  1. Layer Activation Heatmap - activation patterns across models/layers")
print("  2. Neuron Concentration - specialization comparison")
print("  3. Sparsity Patterns - activation sparsity trends")
print("  4. Hypothesis Test - visual test of primitive layer hypothesis")
print("  5. Activation Statistics - mean and std deviation")
print("  6. Top Neuron Distribution - most active neurons per layer")
print("  7. Summary Dashboard - comprehensive overview")
print()

plt.close('all')
