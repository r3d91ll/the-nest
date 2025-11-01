"""
Visualize Fine-Tuning Results
Shows before/after performance improvements from reward-modulated fine-tuning
"""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# Results from fine-tuning experiment
results = {
    'MATH': {'baseline': 0.5490, 'finetuned': 0.6545, 'improvement': 19.23, 'layer_before': 'L3', 'layer_after': 'L1'},
    'GSM8K': {'baseline': 0.5443, 'finetuned': 0.6468, 'improvement': 18.83, 'layer_before': 'L3', 'layer_after': 'L2'},
    'ARC': {'baseline': 0.7235, 'finetuned': 0.7940, 'improvement': 9.74, 'layer_before': 'L3', 'layer_after': 'L3'},
    'Logic': {'baseline': 0.7628, 'finetuned': 0.9722, 'improvement': 27.46, 'layer_before': 'L1', 'layer_after': 'L1'},
    'LSAT': {'baseline': 0.7790, 'finetuned': 0.9720, 'improvement': 24.78, 'layer_before': 'L1', 'layer_after': 'L0'},
    'FOLIO': {'baseline': 0.5973, 'finetuned': 0.7876, 'improvement': 31.86, 'layer_before': 'L3', 'layer_after': 'L1'},
    'MBPP': {'baseline': 0.5366, 'finetuned': 0.7455, 'improvement': 38.94, 'layer_before': 'L3', 'layer_after': 'L2'},
    'Gutenberg': {'baseline': 0.4755, 'finetuned': 0.5887, 'improvement': 23.82, 'layer_before': 'L2', 'layer_after': 'L1'},
}

# Output directory
OUTPUT_DIR = Path("../runs/finetune_20251101_111453/visualizations")
OUTPUT_DIR.mkdir(exist_ok=True)

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
colors = plt.cm.viridis(np.linspace(0.2, 0.9, 8))

# ============================================================================
# Figure 1: Improvement Percentages (Horizontal Bar Chart)
# ============================================================================
fig, ax = plt.subplots(figsize=(12, 8))

domains = list(results.keys())
improvements = [results[d]['improvement'] for d in domains]

# Sort by improvement
sorted_indices = np.argsort(improvements)
domains_sorted = [domains[i] for i in sorted_indices]
improvements_sorted = [improvements[i] for i in sorted_indices]
colors_sorted = [colors[i] for i in sorted_indices]

bars = ax.barh(domains_sorted, improvements_sorted, color=colors_sorted, edgecolor='black', linewidth=1.5)

# Add value labels
for i, (domain, improvement) in enumerate(zip(domains_sorted, improvements_sorted)):
    ax.text(improvement + 0.5, i, f'+{improvement:.1f}%',
            va='center', fontsize=11, fontweight='bold')

# Average line
avg_improvement = np.mean(improvements)
ax.axvline(avg_improvement, color='red', linestyle='--', linewidth=2, label=f'Average: +{avg_improvement:.1f}%')

ax.set_xlabel('Improvement (%)', fontsize=14, fontweight='bold')
ax.set_title('Reward-Modulated Fine-Tuning: Performance Improvement by Domain',
             fontsize=16, fontweight='bold', pad=20)
ax.legend(fontsize=12, loc='lower right')
ax.grid(axis='x', alpha=0.3)
ax.set_xlim(0, max(improvements) + 5)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'improvement_percentages.png', dpi=300, bbox_inches='tight')
print(f"✓ Saved: {OUTPUT_DIR / 'improvement_percentages.png'}")
plt.close()

# ============================================================================
# Figure 2: Before vs After Accuracy (Grouped Bar Chart)
# ============================================================================
fig, ax = plt.subplots(figsize=(14, 8))

domains = list(results.keys())
baseline_acc = [results[d]['baseline'] for d in domains]
finetuned_acc = [results[d]['finetuned'] for d in domains]

x = np.arange(len(domains))
width = 0.35

bars1 = ax.bar(x - width/2, baseline_acc, width, label='Baseline',
               color='#3498db', edgecolor='black', linewidth=1.5)
bars2 = ax.bar(x + width/2, finetuned_acc, width, label='Fine-Tuned',
               color='#e74c3c', edgecolor='black', linewidth=1.5)

# Add value labels
for bar in bars1:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.2f}', ha='center', va='bottom', fontsize=9)

for bar in bars2:
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'{height:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

ax.set_xlabel('Domain', fontsize=14, fontweight='bold')
ax.set_ylabel('Accuracy', fontsize=14, fontweight='bold')
ax.set_title('Baseline vs. Fine-Tuned Accuracy by Domain',
             fontsize=16, fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(domains, rotation=45, ha='right')
ax.legend(fontsize=12, loc='upper left')
ax.grid(axis='y', alpha=0.3)
ax.set_ylim(0, 1.05)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'baseline_vs_finetuned.png', dpi=300, bbox_inches='tight')
print(f"✓ Saved: {OUTPUT_DIR / 'baseline_vs_finetuned.png'}")
plt.close()

# ============================================================================
# Figure 3: Absolute Improvement (Bar Chart)
# ============================================================================
fig, ax = plt.subplots(figsize=(12, 8))

domains = list(results.keys())
absolute_improvements = [results[d]['finetuned'] - results[d]['baseline'] for d in domains]

# Sort by absolute improvement
sorted_indices = np.argsort(absolute_improvements)
domains_sorted = [domains[i] for i in sorted_indices]
abs_imp_sorted = [absolute_improvements[i] for i in sorted_indices]
colors_sorted = [colors[i] for i in sorted_indices]

bars = ax.barh(domains_sorted, abs_imp_sorted, color=colors_sorted, edgecolor='black', linewidth=1.5)

# Add value labels
for i, (domain, improvement) in enumerate(zip(domains_sorted, abs_imp_sorted)):
    ax.text(improvement + 0.005, i, f'+{improvement:.3f}',
            va='center', fontsize=11, fontweight='bold')

ax.set_xlabel('Absolute Accuracy Improvement', fontsize=14, fontweight='bold')
ax.set_title('Absolute Accuracy Gain from Fine-Tuning',
             fontsize=16, fontweight='bold', pad=20)
ax.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'absolute_improvement.png', dpi=300, bbox_inches='tight')
print(f"✓ Saved: {OUTPUT_DIR / 'absolute_improvement.png'}")
plt.close()

# ============================================================================
# Figure 4: Layer Dominance Changes (Sankey-style)
# ============================================================================
fig, ax = plt.subplots(figsize=(14, 10))

# Layer mapping
layer_map = {'L0': 0, 'L1': 1, 'L2': 2, 'L3': 3, 'L4': 4, 'L5': 5}

domains = list(results.keys())
layer_changes = []
for d in domains:
    before = layer_map[results[d]['layer_before']]
    after = layer_map[results[d]['layer_after']]
    layer_changes.append((before, after, d))

# Create scatter plot showing layer transitions
y_positions = np.arange(len(domains))

for i, (before, after, domain) in enumerate(layer_changes):
    # Arrow from before to after
    if before != after:
        ax.annotate('', xy=(1, after), xytext=(0, before),
                   arrowprops=dict(arrowstyle='->', lw=2, color=colors[i], alpha=0.7))
        ax.plot([0, 1], [before, after], 'o-', linewidth=2, markersize=10,
               color=colors[i], alpha=0.7, label=domain)
    else:
        ax.plot([0, 1], [before, after], 'o-', linewidth=2, markersize=10,
               color=colors[i], alpha=0.7, label=domain)

ax.set_xlim(-0.2, 1.2)
ax.set_ylim(-0.5, 5.5)
ax.set_xticks([0, 1])
ax.set_xticklabels(['Before Fine-Tuning', 'After Fine-Tuning'], fontsize=14, fontweight='bold')
ax.set_yticks(range(6))
ax.set_yticklabels(['L0', 'L1', 'L2', 'L3', 'L4', 'L5'], fontsize=12)
ax.set_ylabel('Dominant Layer', fontsize=14, fontweight='bold')
ax.set_title('Layer Dominance Shifts During Fine-Tuning',
             fontsize=16, fontweight='bold', pad=20)
ax.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=10)
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'layer_dominance_changes.png', dpi=300, bbox_inches='tight')
print(f"✓ Saved: {OUTPUT_DIR / 'layer_dominance_changes.png'}")
plt.close()

# ============================================================================
# Figure 5: Performance Matrix (Heatmap)
# ============================================================================
fig, ax = plt.subplots(figsize=(10, 8))

domains = list(results.keys())
data = np.array([[results[d]['baseline'], results[d]['finetuned']] for d in domains])

im = ax.imshow(data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)

# Set ticks
ax.set_xticks([0, 1])
ax.set_xticklabels(['Baseline', 'Fine-Tuned'], fontsize=12, fontweight='bold')
ax.set_yticks(range(len(domains)))
ax.set_yticklabels(domains, fontsize=11)

# Add text annotations
for i in range(len(domains)):
    for j in range(2):
        text = ax.text(j, i, f'{data[i, j]:.3f}',
                      ha="center", va="center", color="black", fontsize=10, fontweight='bold')

# Colorbar
cbar = plt.colorbar(im, ax=ax)
cbar.set_label('Accuracy', fontsize=12, fontweight='bold')

ax.set_title('Accuracy Matrix: Before vs. After Fine-Tuning',
             fontsize=16, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'accuracy_matrix.png', dpi=300, bbox_inches='tight')
print(f"✓ Saved: {OUTPUT_DIR / 'accuracy_matrix.png'}")
plt.close()

# ============================================================================
# Figure 6: Summary Statistics
# ============================================================================
fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 12))

# Top performers
domains = list(results.keys())
improvements = [results[d]['improvement'] for d in domains]
top_3_indices = np.argsort(improvements)[-3:][::-1]
top_domains = [domains[i] for i in top_3_indices]
top_improvements = [improvements[i] for i in top_3_indices]

ax1.bar(top_domains, top_improvements, color=['#e74c3c', '#e67e22', '#f39c12'],
        edgecolor='black', linewidth=2)
ax1.set_ylabel('Improvement (%)', fontsize=12, fontweight='bold')
ax1.set_title('Top 3 Performers', fontsize=14, fontweight='bold')
ax1.grid(axis='y', alpha=0.3)
for i, (domain, imp) in enumerate(zip(top_domains, top_improvements)):
    ax1.text(i, imp + 0.5, f'+{imp:.1f}%', ha='center', fontsize=11, fontweight='bold')

# Average improvement by category
categories = {
    'Math': ['MATH', 'GSM8K'],
    'Logic': ['Logic', 'LSAT', 'FOLIO'],
    'Code': ['MBPP'],
    'Other': ['ARC', 'Gutenberg']
}

cat_names = []
cat_improvements = []
for cat, doms in categories.items():
    avg_imp = np.mean([results[d]['improvement'] for d in doms if d in results])
    cat_names.append(cat)
    cat_improvements.append(avg_imp)

ax2.bar(cat_names, cat_improvements, color=['#3498db', '#9b59b6', '#1abc9c', '#95a5a6'],
        edgecolor='black', linewidth=2)
ax2.set_ylabel('Average Improvement (%)', fontsize=12, fontweight='bold')
ax2.set_title('Improvement by Category', fontsize=14, fontweight='bold')
ax2.grid(axis='y', alpha=0.3)
for i, (cat, imp) in enumerate(zip(cat_names, cat_improvements)):
    ax2.text(i, imp + 0.5, f'+{imp:.1f}%', ha='center', fontsize=11, fontweight='bold')

# Distribution of improvements
ax3.hist(improvements, bins=8, color='#3498db', edgecolor='black', linewidth=1.5, alpha=0.7)
ax3.axvline(np.mean(improvements), color='red', linestyle='--', linewidth=2,
           label=f'Mean: {np.mean(improvements):.1f}%')
ax3.set_xlabel('Improvement (%)', fontsize=12, fontweight='bold')
ax3.set_ylabel('Frequency', fontsize=12, fontweight='bold')
ax3.set_title('Distribution of Improvements', fontsize=14, fontweight='bold')
ax3.legend(fontsize=10)
ax3.grid(alpha=0.3)

# Layer transitions summary
layer_transitions = {}
for d in domains:
    before = results[d]['layer_before']
    after = results[d]['layer_after']
    key = f"{before}→{after}"
    layer_transitions[key] = layer_transitions.get(key, 0) + 1

transitions = list(layer_transitions.keys())
counts = list(layer_transitions.values())

ax4.barh(transitions, counts, color=colors[:len(transitions)], edgecolor='black', linewidth=1.5)
ax4.set_xlabel('Number of Domains', fontsize=12, fontweight='bold')
ax4.set_title('Layer Dominance Transitions', fontsize=14, fontweight='bold')
ax4.grid(axis='x', alpha=0.3)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / 'summary_statistics.png', dpi=300, bbox_inches='tight')
print(f"✓ Saved: {OUTPUT_DIR / 'summary_statistics.png'}")
plt.close()

print(f"\n{'='*80}")
print("VISUALIZATION COMPLETE")
print(f"{'='*80}")
print(f"All visualizations saved to: {OUTPUT_DIR}")
print(f"\nKey Findings:")
print(f"  • Average improvement: +{np.mean(improvements):.2f}%")
print(f"  • Best performer: {top_domains[0]} (+{top_improvements[0]:.2f}%)")
print(f"  • Largest absolute gain: {max(absolute_improvements):.3f} accuracy points")
print(f"  • Most common layer shift: L3 → L1/L2 (deeper → shallower)")
