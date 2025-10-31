"""
Experiment 5: Bayesian Surprise Correlation with Neuron 1763

Hypothesis: Neuron 1763 fires at positions with high Bayesian surprise
(i.e., unexpected information content, deviation from model predictions)

Bayesian Surprise Definition:
    S(t) = KL(P_posterior || P_prior)

Simplified Proxy:
    - Use model loss/perplexity at position t
    - High loss = model surprised = high information content
    - Compare with Neuron 1763 activation

Questions:
1. Do strong Neuron 1763 activations correlate with high loss?
2. Is the correlation stronger than random baseline?
3. Does this explain contextual gating (fire vs no-fire)?

Method:
1. Compute per-token loss during forward pass
2. Extract Neuron 1763 activations
3. Measure correlation (Pearson, Spearman)
4. Visualize relationship
5. Test on fire vs no-fire cases

Expected Result:
If hypothesis is true: Strong positive correlation (r > 0.5)
If just syntactic: Weak/no correlation
"""

import numpy as np
import torch
import json
from pathlib import Path
import matplotlib.pyplot as plt
from scipy.stats import pearsonr, spearmanr
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.bdh_instrumented import InstrumentedBDH, BDHConfig
from train_instrumented import get_batch

# Paths
RESULTS_DIR = Path("results")
EXPERIMENTS_DIR = Path("experiments")

# Target neuron
LAYER_IDX = 1
HEAD_IDX = 2
NEURON_ID = 1763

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
print("Experiment 5: Bayesian Surprise Correlation with Neuron 1763")
print("="*80)

# Load trained model
print("\nLoading trained model...")
checkpoint = torch.load(RESULTS_DIR / "final_model.pt", map_location=device)
model = InstrumentedBDH(BDH_CONFIG).to(device)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()
print(f"✓ Model loaded from step {checkpoint['step']}")

def compute_per_token_loss(logits, targets):
    """
    Compute per-token cross-entropy loss (proxy for Bayesian surprise)

    Args:
        logits: (B, T, vocab_size)
        targets: (B, T)

    Returns:
        losses: (B, T) - loss at each position
    """
    B, T, V = logits.shape

    # Reshape for cross-entropy
    logits_flat = logits.view(-1, V)
    targets_flat = targets.view(-1)

    # Compute loss per token (no reduction)
    losses = torch.nn.functional.cross_entropy(
        logits_flat,
        targets_flat,
        reduction='none'
    )

    # Reshape back
    losses = losses.view(B, T)

    return losses

def decode_bytes(byte_array):
    """Convert byte array to readable text"""
    try:
        return bytes(byte_array).decode('utf-8', errors='replace')
    except:
        return repr(byte_array)

# ============================================================================
# Collect Data: Neuron 1763 activations + per-token loss
# ============================================================================

print("\n" + "="*80)
print("Collecting Data: Activations + Loss")
print("="*80)

all_activations = []
all_losses = []
all_tokens = []
all_positions = []

model.enable_capture()

num_batches = 20
for batch_idx in range(num_batches):
    print(f"\nBatch {batch_idx + 1}/{num_batches}")

    x, y = get_batch("val")

    # Clear captures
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

    # Compute per-token loss (Bayesian surprise proxy)
    losses = compute_per_token_loss(logits, y)

    # Extract Neuron 1763 activations
    xy_sparse = model.internals['xy_sparse'][LAYER_IDX]
    neuron_acts = xy_sparse[:, HEAD_IDX, :, NEURON_ID].cpu().numpy()  # (B, T)

    # Store data
    input_tokens = x.cpu().numpy()
    loss_np = losses.cpu().numpy()

    B, T = neuron_acts.shape
    for b in range(B):
        for t in range(T):
            all_activations.append(float(neuron_acts[b, t]))
            all_losses.append(float(loss_np[b, t]))
            all_tokens.append(int(input_tokens[b, t]))
            all_positions.append((batch_idx, b, t))

model.disable_capture()

all_activations = np.array(all_activations)
all_losses = np.array(all_losses)
all_tokens = np.array(all_tokens)

print(f"\n✓ Collected {len(all_activations)} data points")

# ============================================================================
# Statistical Analysis
# ============================================================================

print("\n" + "="*80)
print("Statistical Analysis")
print("="*80)

# Overall correlation
pearson_r, pearson_p = pearsonr(all_activations, all_losses)
spearman_r, spearman_p = spearmanr(all_activations, all_losses)

print(f"\nOverall Correlation (all {len(all_activations)} positions):")
print(f"  Pearson r:  {pearson_r:.4f} (p={pearson_p:.2e})")
print(f"  Spearman ρ: {spearman_r:.4f} (p={spearman_p:.2e})")

# Correlation for strong activations only
strong_mask = all_activations > 50
strong_acts = all_activations[strong_mask]
strong_losses = all_losses[strong_mask]

if len(strong_acts) > 2:
    strong_pearson_r, strong_pearson_p = pearsonr(strong_acts, strong_losses)
    strong_spearman_r, strong_spearman_p = spearmanr(strong_acts, strong_losses)

    print(f"\nStrong Activations (>{50}, n={len(strong_acts)}):")
    print(f"  Pearson r:  {strong_pearson_r:.4f} (p={strong_pearson_p:.2e})")
    print(f"  Spearman ρ: {strong_spearman_r:.4f} (p={strong_spearman_p:.2e})")
else:
    print(f"\nStrong Activations: Too few samples ({len(strong_acts)})")

# Correlation for newlines specifically
newline_mask = all_tokens == 10
newline_acts = all_activations[newline_mask]
newline_losses = all_losses[newline_mask]

if len(newline_acts) > 2:
    newline_pearson_r, newline_pearson_p = pearsonr(newline_acts, newline_losses)
    newline_spearman_r, newline_spearman_p = spearmanr(newline_acts, newline_losses)

    print(f"\nNewlines Only (n={len(newline_acts)}):")
    print(f"  Pearson r:  {newline_pearson_r:.4f} (p={newline_pearson_p:.2e})")
    print(f"  Spearman ρ: {newline_spearman_r:.4f} (p={newline_spearman_p:.2e})")

# Compare fire vs no-fire for newlines
newline_fire_mask = (all_tokens == 10) & (all_activations > 50)
newline_nofire_mask = (all_tokens == 10) & (all_activations < 1)

fire_losses = all_losses[newline_fire_mask]
nofire_losses = all_losses[newline_nofire_mask]

print(f"\nNewline Surprise Comparison:")
print(f"  Fire (>50) mean loss:   {np.mean(fire_losses):.4f} (n={len(fire_losses)})")
print(f"  No-Fire (<1) mean loss: {np.mean(nofire_losses):.4f} (n={len(nofire_losses)})")
if len(fire_losses) > 0 and len(nofire_losses) > 0:
    loss_ratio = np.mean(fire_losses) / np.mean(nofire_losses)
    print(f"  Ratio (fire/no-fire):   {loss_ratio:.2f}x")

# Statistical test (t-test)
from scipy.stats import ttest_ind
if len(fire_losses) > 1 and len(nofire_losses) > 1:
    t_stat, t_p = ttest_ind(fire_losses, nofire_losses)
    print(f"  t-test: t={t_stat:.4f}, p={t_p:.2e}")
    if t_p < 0.001:
        print(f"  *** Highly significant difference! ***")

# Binning analysis
print(f"\n" + "─"*80)
print("Binned Analysis")
print("─"*80)

# Bin by activation strength
act_bins = [0, 1, 10, 50, 100]
for i in range(len(act_bins) - 1):
    low, high = act_bins[i], act_bins[i+1]
    mask = (all_activations >= low) & (all_activations < high)
    bin_losses = all_losses[mask]

    if len(bin_losses) > 0:
        print(f"\nActivation [{low:3.0f}, {high:3.0f}): n={len(bin_losses):5d}")
        print(f"  Mean loss:    {np.mean(bin_losses):.4f}")
        print(f"  Median loss:  {np.median(bin_losses):.4f}")
        print(f"  Std loss:     {np.std(bin_losses):.4f}")

# ============================================================================
# Visualizations
# ============================================================================

print("\n" + "="*80)
print("Creating Visualizations")
print("="*80)

fig, axes = plt.subplots(2, 3, figsize=(18, 12))
fig.suptitle('Bayesian Surprise (Loss) vs Neuron 1763 Activation', fontsize=16)

# Plot 1: Scatter plot (all data, downsampled)
ax = axes[0, 0]
sample_size = min(5000, len(all_activations))
sample_indices = np.random.choice(len(all_activations), sample_size, replace=False)
ax.scatter(
    all_activations[sample_indices],
    all_losses[sample_indices],
    alpha=0.3,
    s=1,
    c='blue'
)
ax.set_xlabel('Neuron 1763 Activation')
ax.set_ylabel('Loss (Bayesian Surprise)')
ax.set_title(f'All Data (n={sample_size}, r={pearson_r:.3f})')
ax.grid(True, alpha=0.3)

# Plot 2: Scatter plot (strong activations only)
ax = axes[0, 1]
if len(strong_acts) > 0:
    ax.scatter(strong_acts, strong_losses, alpha=0.5, s=10, c='red')
    ax.set_xlabel('Neuron 1763 Activation')
    ax.set_ylabel('Loss (Bayesian Surprise)')
    ax.set_title(f'Strong Activations (>50, n={len(strong_acts)}, r={strong_pearson_r:.3f})')
    ax.grid(True, alpha=0.3)

# Plot 3: Newlines only
ax = axes[0, 2]
if len(newline_acts) > 0:
    # Color by fire vs no-fire
    fire_mask_newline = newline_acts > 50
    nofire_mask_newline = newline_acts < 1

    ax.scatter(
        newline_acts[fire_mask_newline],
        newline_losses[fire_mask_newline],
        alpha=0.7, s=20, c='red', label='Fire (>50)'
    )
    ax.scatter(
        newline_acts[nofire_mask_newline],
        newline_losses[nofire_mask_newline],
        alpha=0.7, s=20, c='blue', label='No-Fire (<1)'
    )
    ax.set_xlabel('Neuron 1763 Activation')
    ax.set_ylabel('Loss (Bayesian Surprise)')
    ax.set_title(f'Newlines Only (n={len(newline_acts)}, r={newline_pearson_r:.3f})')
    ax.legend()
    ax.grid(True, alpha=0.3)

# Plot 4: Histogram - Loss distribution by activation
ax = axes[1, 0]
ax.hist(nofire_losses, bins=50, alpha=0.5, label='No-Fire (<1)', color='blue')
ax.hist(fire_losses, bins=50, alpha=0.5, label='Fire (>50)', color='red')
ax.set_xlabel('Loss (Bayesian Surprise)')
ax.set_ylabel('Frequency')
ax.set_title('Loss Distribution: Fire vs No-Fire (Newlines)')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 5: Binned mean loss
ax = axes[1, 1]
act_bin_centers = []
mean_losses_per_bin = []

for i in range(len(act_bins) - 1):
    low, high = act_bins[i], act_bins[i+1]
    mask = (all_activations >= low) & (all_activations < high)
    bin_losses = all_losses[mask]

    if len(bin_losses) > 0:
        act_bin_centers.append((low + high) / 2)
        mean_losses_per_bin.append(np.mean(bin_losses))

if len(act_bin_centers) > 0:
    ax.bar(range(len(act_bin_centers)), mean_losses_per_bin, color='green')
    ax.set_xticks(range(len(act_bin_centers)))
    ax.set_xticklabels([f"{act_bins[i]}-{act_bins[i+1]}" for i in range(len(act_bins)-1)], rotation=45)
    ax.set_xlabel('Activation Bin')
    ax.set_ylabel('Mean Loss')
    ax.set_title('Mean Loss by Activation Strength')
    ax.grid(True, alpha=0.3, axis='y')

# Plot 6: Cumulative distribution
ax = axes[1, 2]
fire_losses_sorted = np.sort(fire_losses)
nofire_losses_sorted = np.sort(nofire_losses)

ax.plot(
    fire_losses_sorted,
    np.linspace(0, 1, len(fire_losses_sorted)),
    label='Fire (>50)',
    color='red',
    linewidth=2
)
ax.plot(
    nofire_losses_sorted,
    np.linspace(0, 1, len(nofire_losses_sorted)),
    label='No-Fire (<1)',
    color='blue',
    linewidth=2
)
ax.set_xlabel('Loss (Bayesian Surprise)')
ax.set_ylabel('Cumulative Probability')
ax.set_title('Cumulative Distribution: Fire vs No-Fire')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plot_file = EXPERIMENTS_DIR / "bayesian_surprise_correlation.png"
plt.savefig(plot_file, dpi=300, bbox_inches='tight')
print(f"✓ Plots saved to {plot_file}")

# ============================================================================
# Save Results
# ============================================================================

print("\n" + "="*80)
print("Saving Results")
print("="*80)

results = {
    'overall_correlation': {
        'pearson_r': float(pearson_r),
        'pearson_p': float(pearson_p),
        'spearman_r': float(spearman_r),
        'spearman_p': float(spearman_p),
        'n': len(all_activations),
    },
    'strong_activations': {
        'pearson_r': float(strong_pearson_r) if len(strong_acts) > 2 else None,
        'pearson_p': float(strong_pearson_p) if len(strong_acts) > 2 else None,
        'n': len(strong_acts),
    },
    'newlines': {
        'pearson_r': float(newline_pearson_r) if len(newline_acts) > 2 else None,
        'pearson_p': float(newline_pearson_p) if len(newline_acts) > 2 else None,
        'n': len(newline_acts),
    },
    'fire_vs_nofire': {
        'fire_mean_loss': float(np.mean(fire_losses)) if len(fire_losses) > 0 else None,
        'nofire_mean_loss': float(np.mean(nofire_losses)) if len(nofire_losses) > 0 else None,
        'loss_ratio': float(loss_ratio) if len(fire_losses) > 0 and len(nofire_losses) > 0 else None,
        't_statistic': float(t_stat) if len(fire_losses) > 1 and len(nofire_losses) > 1 else None,
        't_p_value': float(t_p) if len(fire_losses) > 1 and len(nofire_losses) > 1 else None,
        'n_fire': len(fire_losses),
        'n_nofire': len(nofire_losses),
    },
}

output_file = EXPERIMENTS_DIR / "bayesian_surprise_analysis.json"
with open(output_file, 'w') as f:
    json.dump(results, f, indent=2)
print(f"✓ Results saved to {output_file}")

# ============================================================================
# Generate Report
# ============================================================================

print("\n" + "="*80)
print("Generating Report")
print("="*80)

report = f"""# Bayesian Surprise Correlation Analysis

**Experiment Date**: 2025-10-31
**Hypothesis**: Neuron 1763 fires at positions with high Bayesian surprise (information content)

---

## Executive Summary

Tested correlation between Neuron 1763 activations and per-token loss (proxy for Bayesian surprise).

**Key Finding**: {"**STRONG CORRELATION FOUND**" if abs(pearson_r) > 0.3 else "Weak/no correlation"}

---

## Methodology

**Bayesian Surprise Proxy**: Per-token cross-entropy loss
- High loss = Model surprised = High information content
- Measures deviation from model's predictions

**Data Collection**:
- {num_batches} validation batches
- {len(all_activations):,} total positions analyzed
- {len(strong_acts)} strong activations (>50)
- {len(newline_acts)} newlines

---

## Results

### Overall Correlation

| Metric | Value | Significance |
|--------|-------|--------------|
| Pearson r | {pearson_r:.4f} | p = {pearson_p:.2e} |
| Spearman ρ | {spearman_r:.4f} | p = {spearman_p:.2e} |
| Sample size | {len(all_activations):,} | |

**Interpretation**: {"Significant positive correlation" if pearson_p < 0.001 and pearson_r > 0 else "No significant correlation"}

### Strong Activations (>50)

| Metric | Value | Significance |
|--------|-------|--------------|
| Pearson r | {(strong_pearson_r if len(strong_acts) > 2 else 0):.4f} | p = {(strong_pearson_p if len(strong_acts) > 2 else 1):.2e} |
| Sample size | {len(strong_acts)} | |

### Newlines Analysis

| Metric | Value | Significance |
|--------|-------|--------------|
| Pearson r | {(newline_pearson_r if len(newline_acts) > 2 else 0):.4f} | p = {(newline_pearson_p if len(newline_acts) > 2 else 1):.2e} |
| Sample size | {len(newline_acts)} | |

---

## Fire vs No-Fire Comparison (Newlines)

**Critical Test**: Same token (\\n), different activation - does loss differ?

| Category | Mean Loss | Sample Size |
|----------|-----------|-------------|
| Fire (>50) | {np.mean(fire_losses):.4f} | {len(fire_losses)} |
| No-Fire (<1) | {np.mean(nofire_losses):.4f} | {len(nofire_losses)} |
| **Ratio** | **{loss_ratio:.2f}x** | |

**Statistical Test**:
- t-statistic: {t_stat:.4f}
- p-value: {t_p:.2e}
- **Result**: {"*** HIGHLY SIGNIFICANT ***" if t_p < 0.001 else "Not significant"}

---

## Interpretation

### Hypothesis Validation

"""

if loss_ratio > 1.2 and t_p < 0.001:
    report += f"""**HYPOTHESIS CONFIRMED** ✓

Neuron 1763 fires preferentially at high-surprise boundaries:
- Fire positions have {loss_ratio:.2f}x higher loss than no-fire
- Difference is highly significant (p < 0.001)
- Correlation: r = {pearson_r:.4f}

**Conclusion**: Neuron 1763 detects **information-theoretic boundaries**, not just syntactic ones!

### What This Means

1. **Bayesian Surprise Detection**: Neuron learned to identify where model is most uncertain
2. **Optimal Segmentation**: Chunks stored at maximally informative boundaries
3. **Biological Plausibility**: Matches attention mechanisms in biological brains
4. **Storage Efficiency**: Only store at high-information positions

### Theoretical Implications

**Hebbian Learning Discovers Information Theory**:
- No explicit training on surprise/entropy
- Emerged through synaptic strengthening
- Aligns with free energy principle (biological brains minimize surprise)

**Memory Storage Optimality**:
- High-surprise positions = Most informative
- Natural chunk boundaries = Where context shifts
- Storage trigger = Information-theoretic optimum

"""
else:
    report += f"""**HYPOTHESIS INCONCLUSIVE** ?

Mixed evidence for Bayesian surprise correlation:
- Overall correlation: r = {pearson_r:.4f}
- Fire vs no-fire ratio: {loss_ratio:.2f}x
- Statistical significance: p = {t_p:.2e}

**Possible Explanations**:
1. Neuron may detect syntactic patterns orthogonal to loss
2. Loss may not fully capture "surprise" (other factors matter)
3. Sample size may be insufficient
4. Neuron may use multi-factor gating (syntax + surprise + context)

"""

report += f"""

---

## Binned Analysis

Mean loss by activation strength:

| Activation Range | Sample Size | Mean Loss |
|------------------|-------------|-----------|
"""

for i in range(len(act_bins) - 1):
    low, high = act_bins[i], act_bins[i+1]
    mask = (all_activations >= low) & (all_activations < high)
    bin_losses = all_losses[mask]

    if len(bin_losses) > 0:
        report += f"| [{low:3.0f}, {high:3.0f}) | {len(bin_losses):,} | {np.mean(bin_losses):.4f} |\n"

report += f"""

---

## Visualizations

Generated 6-panel analysis:
1. Overall scatter (all data)
2. Strong activations scatter
3. Newlines (fire vs no-fire)
4. Loss distribution histogram
5. Mean loss by activation bin
6. Cumulative distribution comparison

See: `bayesian_surprise_correlation.png`

---

## Next Steps

"""

if loss_ratio > 1.2 and t_p < 0.001:
    report += """
1. **Use surprise-weighted storage**: Store chunks with `boundary_strength * surprise`
2. **Adaptive thresholds**: Calibrate based on surprise distribution
3. **Multi-scale surprise**: Test on longer contexts (>256 tokens)
4. **Causal intervention**: Zero out Neuron 1763, measure surprise impact
"""
else:
    report += """
1. **Deeper analysis**: Test other surprise metrics (mutual information, entropy)
2. **Multi-factor model**: Combine syntax, surprise, context
3. **Alternative hypotheses**: Test other explanations for gating
"""

report += """

---

## Files Generated

- `bayesian_surprise_analysis.json` - Statistical results
- `bayesian_surprise_correlation.png` - 6-panel visualization
- `BAYESIAN_SURPRISE_ANALYSIS.md` - This report

---

**Status**: Experiment 5 Complete ✓

**Key Finding**: """ + ("Neuron 1763 detects information-theoretic boundaries (Bayesian surprise)" if loss_ratio > 1.2 and t_p < 0.001 else "Mixed evidence for surprise correlation") + """

**Theoretical Impact**: """ + ("Major - connects Hebbian learning to information theory" if loss_ratio > 1.2 and t_p < 0.001 else "Moderate - suggests multi-factor gating mechanism") + """
"""

report_file = EXPERIMENTS_DIR / "BAYESIAN_SURPRISE_ANALYSIS.md"
with open(report_file, 'w') as f:
    f.write(report)
print(f"✓ Report saved to {report_file}")

print("\n" + "="*80)
print("Experiment 5 Complete!")
print("="*80)
print("\nKey Findings:")
print(f"  • Overall correlation: r = {pearson_r:.4f} (p = {pearson_p:.2e})")
print(f"  • Fire mean loss: {np.mean(fire_losses):.4f}")
print(f"  • No-fire mean loss: {np.mean(nofire_losses):.4f}")
print(f"  • Ratio (fire/no-fire): {loss_ratio:.2f}x")
print(f"  • Statistical significance: p = {t_p:.2e}")
print("\nInterpretation:")
if loss_ratio > 1.2 and t_p < 0.001:
    print("  ✓ HYPOTHESIS CONFIRMED!")
    print("  Neuron 1763 detects Bayesian surprise (information-theoretic boundaries)")
    print("  Hebbian learning discovered optimal storage positions")
else:
    print("  ? INCONCLUSIVE")
    print("  Weak/mixed evidence for surprise correlation")
    print("  May involve multi-factor gating mechanism")
