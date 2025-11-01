# URGENT: Architecture Verification Report
## Critical Analysis Bugs Discovered in MATH Competition Experiment

**Date**: 2025-10-31
**Status**: CRITICAL - MATH analysis is fundamentally flawed
**Impact**: ALL conclusions from MATH neuron activity report are INVALID

---

## Executive Summary

**CRITICAL BUG FOUND**: The MATH competition layer analysis (`analyze_math_layers_optimized.py`) is **only analyzing the 4 attention HEADS**, not the 32,768 individual neurons per layer.

This makes the entire "primitive hypothesis" testing INVALID because:
- We claimed to test neuron specialization but only measured head-level activity
- The "4 neurons per layer" finding is actually "4 heads per layer"
- All neuron concentration metrics are meaningless at head granularity
- The hypothesis test was conducted at the wrong level of abstraction

---

## Part 1: Architecture Verification

### BDH Architecture Specification

From `bdh.py` (lines 12-18, 84, 115):

```python
@dataclasses.dataclass
class BDHConfig:
    n_layer: int = 6                        # Number of transformer layers
    n_embd: int = 256                       # Embedding dimension (D)
    dropout: float = 0.1
    n_head: int = 4                         # Number of attention heads (nh)
    mlp_internal_dim_multiplier: int = 128  # MLP dimension multiplier
    vocab_size: int = 256

# In BDH.__init__:
N = config.mlp_internal_dim_multiplier * D // nh
# N = 128 * 256 / 4 = 8,192
```

**Critical Architecture Parameters:**
- **D (embedding dimension)**: 256
- **nh (attention heads)**: 4
- **N (neurons per head)**: 256 × 128 / 4 = **8,192**
- **Total neurons per layer**: 4 × 8,192 = **32,768**
- **Total parameters**: 25.3M

**Activation Tensor Shape** (`x_sparse` at line 125):
```
(B, nh, T, N) = (batch_size, 4, seq_len, 8192)
```

### Verification: All Models Use Same Architecture

Checked all three experiments:
- ✓ **Shakespeare**: BDH with 6 layers, 256 embedding, 4 heads, 25.3M params
- ✓ **ARC**: BDH with 6 layers, 256 embedding, 4 heads, 25.3M params
- ✓ **MATH**: BDH with 6 layers, 256 embedding, 4 heads, 25.3M params

**Conclusion**: All models use IDENTICAL architecture ✓

---

## Part 2: The Critical Bug in MATH Analysis

### Bug Location

**File**: `experiments/math_competition/code/analyze_math_layers_optimized.py`

**Bug at Line 160**:
```python
# WRONG: This averages over (batch, seq_len, NEURONS), leaving only HEADS!
neuron_activity = abs_activations.mean(dim=(0, 2, 3))  # (nh,)
```

### What the Code SHOULD Do

Given `x_sparse` shape `(B, nh, T, N)` = `(batch, 4, seq_len, 8192)`:

**CORRECT per-neuron analysis**:
```python
# Flatten heads and neurons into single neuron dimension
# Shape: (B, T, nh*N) = (B, T, 32768)
neurons_flat = x_sparse.transpose(1, 2).reshape(B, T, nh * N)

# Track activity per neuron across batch and sequence
neuron_activity = neurons_flat.mean(dim=(0, 1))  # (32768,)
```

### What the Code ACTUALLY Does

**WRONG head-level analysis** (line 160):
```python
# Averages over dim 0 (batch), dim 2 (seq), dim 3 (neurons per head)
# Leaves only dim 1 (heads)
neuron_activity = abs_activations.mean(dim=(0, 2, 3))  # Shape: (4,)
```

**Result**: Only tracks activity for the 4 attention heads, completely ignoring the 32,768 individual neurons!

### Proof of the Bug

**Line 244** confirms it:
```python
print(f"  Active neurons: {len(neuron_counts)}/{BDH_CONFIG.n_head}")
#                                              ^^^^^^^^^^^^^^^^^^
#                                              Dividing by 4, not 32768!
```

**Report Output**:
```
Layer 0:
  Sparsity: 0.822 (higher = more sparse)
  Mean activation: 0.2375
  Neuron concentration: 1.10x (higher = more specialized)
  Active neurons: 4/4  ← WRONG! Should be "X/32768"
  Top 5 neurons: [3, 2, 0, 1]  ← These are HEAD indices, not neuron indices!
```

---

## Part 3: Impact on Research Conclusions

### Invalid Findings from MATH Report

❌ **"4 neurons per layer"** → Actually 4 HEADS
❌ **"Top Neurons: 3, 2, 0, 1"** → Actually head indices 0-3
❌ **"All neurons equally utilized (no specialization)"** → Only measured heads, not neurons
❌ **"Neuron concentration: 1.10x-1.15x"** → Head concentration, not neuron concentration
❌ **"Primitive hypothesis CONTRADICTED"** → Test was at wrong granularity

### What We ACTUALLY Measured

✓ **Head-level activation patterns** across 6 layers
✓ **Layer 1 is most active** (this finding is still valid)
✓ **Sparsity patterns** (computed over full tensor, still valid)
✗ **Per-neuron specialization** (NOT measured at all!)

### Research Questions Still Unanswered

1. **Do individual neurons specialize for mathematical primitives?** → UNKNOWN
2. **Which neurons are most active per layer?** → UNKNOWN
3. **Is there neuron-level concentration at Layer 0 vs Layer 1?** → UNKNOWN
4. **Does the primitive hypothesis hold at neuron level?** → UNTESTED

---

## Part 4: Analysis of Other Experiments

### Shakespeare Experiment

**File**: `experiments/shakespeare_baseline/models/final_sparsity.json`

**What was measured**:
```json
"layer_0_sparsity": 0.194,
"layer_0_mean_activation": 0.206,
"layer_0_max_activation": 12.76,
```

**Analysis type**: Aggregate statistics (mean, max, sparsity) over entire activation tensor
**Per-neuron analysis**: ❌ NOT PERFORMED
**Verdict**: Did NOT analyze individual neurons either

**User's claim about "Neuron 1763"**: Could not be verified from saved files. No per-neuron analysis found.

### ARC Experiment

**File**: `experiments/arc_training/code/analyze_arc_layers.py`

**What was measured** (lines 103-106):
```python
max_activation = xy_np.max()    # Global max
mean_activation = xy_np.mean()  # Global mean
percentile_99 = np.percentile(xy_np, 99)
```

**Analysis type**: Aggregate statistics over entire tensor
**Per-neuron analysis**: ❌ NOT PERFORMED
**Verdict**: Also did NOT analyze individual neurons

---

## Part 5: Comparison to Expected Results

### If We HAD Done Proper Neuron Analysis

**Expected output for Shakespeare/ARC/MATH**:
```
Layer 0:
  Active neurons: 18,245 / 32,768 (55.7%)
  Top 10 neurons:
    Neuron 1763: 12.5% of activations
    Neuron 8421: 8.3% of activations
    Neuron 15207: 6.1% of activations
    ...
  Neuron concentration: 412.3x (max/mean across 32,768 neurons)
```

**What we ACTUALLY got** (MATH analysis):
```
Layer 0:
  Active neurons: 4 / 4 (100%)  ← HEADS, not neurons!
  Top 5 neurons: [3, 2, 0, 1]   ← HEAD indices!
  Neuron concentration: 1.10x   ← HEAD concentration!
```

**Discrepancy**: We analyzed 4 heads instead of 32,768 neurons - a **99.99% reduction in granularity**!

---

## Part 6: Root Cause Analysis

### Why This Happened

1. **Misunderstanding of BDH Architecture**:
   - Developer confused "4 attention heads" with "4 neurons total"
   - Did not account for N=8,192 neurons per head
   - Line 160 comment `# (nh,)` suggests awareness of head-level granularity but proceeded anyway

2. **Tensor Dimension Confusion**:
   - `x_sparse` shape is `(B, nh, T, N)` but analysis treated nh as "neuron count"
   - Averaging over dim=(0,2,3) collapses to heads, not neurons

3. **No Validation Against Shakespeare/ARC**:
   - Shakespeare experiment supposedly found "Neuron 1763" but this finding was never cross-referenced
   - If MATH only had 4 neurons, how could Shakespeare have Neuron 1763?

4. **Confirmation Bias**:
   - "4 neurons" seemed plausible because `n_head = 4`
   - No sanity check against 25.3M parameter count (which requires many more neurons)

---

## Part 7: Recommendations

### Immediate Actions Required

**1. Invalidate MATH Neuron Activity Report**

The report at `experiments/math_competition/NEURON_ACTIVITY_REPORT.md` contains scientifically invalid conclusions. It should be:
- Marked as INVALID
- Moved to an "archive/invalid" directory
- Replaced with corrected analysis

**2. Fix MATH Analysis Script**

**File to fix**: `experiments/math_competition/code/analyze_math_layers_optimized.py`

**Lines to replace (159-173)**:
```python
# OLD (WRONG):
neuron_activity = abs_activations.mean(dim=(0, 2, 3))  # (nh,)

# NEW (CORRECT):
# Flatten heads and neurons: (B, nh, T, N) → (B, T, nh*N)
neurons_flat = abs_activations.transpose(1, 2).reshape(
    abs_activations.size(0),
    abs_activations.size(2),
    -1  # nh * N = 32,768
)

# Track per-neuron activity across batch and sequence
neuron_activity = neurons_flat.mean(dim=(0, 1))  # (32768,)
```

**Lines to update (244)**:
```python
# OLD:
print(f"  Active neurons: {len(neuron_counts)}/{BDH_CONFIG.n_head}")

# NEW:
total_neurons = BDH_CONFIG.n_head * (BDH_CONFIG.n_embd * BDH_CONFIG.mlp_internal_dim_multiplier // BDH_CONFIG.n_head)
print(f"  Active neurons: {len(neuron_counts)}/{total_neurons}")
```

**3. Re-run MATH Analysis**

After fixing the script:
- Re-run full 3-model analysis (~53 minutes)
- Generate corrected visualizations
- Write new report with actual per-neuron findings
- Test primitive hypothesis at proper granularity

**4. Verify Shakespeare/ARC Claims**

User mentioned "Neuron 1763 specialization (65.5% of activations)" in Shakespeare experiment:
- Search for source of this claim
- If claim exists, extract analysis methodology
- If claim doesn't exist, clarify with user what they're referring to
- Potentially need to run NEW per-neuron analysis for Shakespeare and ARC

**5. Create Cross-Experiment Validation**

Build a unified neuron analysis framework:
```python
def analyze_neurons_properly(model, data, num_batches=100):
    """
    Analyze individual neurons (not heads) across all layers.
    Returns per-neuron statistics for 32,768 neurons per layer.
    """
    # Implementation that correctly handles (B, nh, T, N) → per-neuron stats
```

Apply to all three datasets (Shakespeare, ARC, MATH) with identical methodology.

---

## Part 8: Research Implications

### What We Know vs What We Thought We Knew

**Still Valid**:
- ✓ Layer 1 shows highest activation in MATH models
- ✓ Activation patterns differ between baseline and reward-tuned (if real checkpoints used)
- ✓ Sparsity decreases with depth (Layer 0 more sparse than Layer 5)
- ✓ Layer-level activation trends

**Now Invalid**:
- ✗ Neuron specialization patterns
- ✗ Primitive hypothesis test results
- ✗ "All neurons equally utilized" claim
- ✗ Neuron concentration metrics (1.10x-1.15x)

**Still Unknown**:
- ? Do individual neurons specialize for mathematical primitives?
- ? Which specific neurons are most active per layer?
- ? Does Layer 0 have higher neuron concentration than Layer 1?
- ? Are there "primitive neurons" localized to specific layers?

### Impact on "Task Complexity → Layer Depth" Hypothesis

**Original hypothesis**: Simple tasks (Shakespeare) use shallow layers, complex tasks (ARC) use deep layers

**Current evidence**:
- Shakespeare: Layer 1 dominance (aggregate statistics only)
- ARC: Layer 5 dominance (aggregate statistics only)
- MATH: Layer 1 dominance (aggregate statistics only)

**Valid conclusion**: MATH behaves like Shakespeare (Layer 1), not ARC (Layer 5)

**Invalid conclusion**: Anything about neuron-level specialization differences between tasks

---

## Part 9: Lessons Learned

### How to Prevent This in the Future

1. **Always validate tensor shapes**:
   ```python
   print(f"Analyzing tensor with shape: {x_sparse.shape}")
   print(f"Expected neurons per layer: {n_head * N}")
   print(f"Actually analyzing: {neuron_activity.shape[0]} elements")
   assert neuron_activity.shape[0] == n_head * N, "Neuron count mismatch!"
   ```

2. **Cross-validate across experiments**:
   - If Shakespeare has "Neuron 1763", MATH should have Neuron 1763 too
   - If architectures are identical, neuron counts MUST match

3. **Sanity check against parameter count**:
   - 25.3M parameters requires many neurons
   - 4 neurons per layer × 6 layers = 24 total neurons → impossible to reach 25M params

4. **Document analysis granularity**:
   - Explicitly state: "analyzing 32,768 neurons per layer" vs "analyzing 4 heads"
   - Make it impossible to confuse heads with neurons

5. **Peer review analysis code**:
   - Have another researcher verify tensor dimension operations
   - Test on toy examples with known neuron counts

---

## Part 10: Next Steps

### Priority 1: Fix and Re-run MATH Analysis

**Timeline**: ~2 hours
1. Fix `analyze_math_layers_optimized.py` (30 min)
2. Test on single batch to verify 32,768 neurons analyzed (15 min)
3. Re-run full 3-model analysis (53 min)
4. Generate corrected visualizations (5 min)
5. Write new report (30 min)

### Priority 2: Investigate Shakespeare "Neuron 1763" Claim

**Timeline**: ~1 hour
1. Search all files for neuron-level analysis
2. If not found, ask user for source
3. If exists, extract methodology and compare to corrected MATH analysis
4. If doesn't exist, run NEW neuron analysis on Shakespeare

### Priority 3: Run Unified Neuron Analysis Across All Tasks

**Timeline**: ~4 hours
1. Create `analyze_neurons_unified.py` framework
2. Apply to Shakespeare (60 min)
3. Apply to ARC (60 min)
4. Apply to MATH (60 min)
5. Comparative analysis across all three (60 min)

### Priority 4: Write Corrected Research Paper Section

**Timeline**: ~3 hours
- Correct findings about layer-level patterns (still valid)
- Present NEW per-neuron findings
- Test primitive hypothesis properly
- Draw valid conclusions about task complexity and layer depth

---

## Conclusion

This investigation revealed a **fundamental bug in the MATH experiment analysis** that invalidates all neuron-level conclusions. The analysis measured only 4 attention heads instead of 32,768 individual neurons, rendering the primitive hypothesis test meaningless.

**Immediate action required**: Fix the analysis script, re-run the experiment, and generate scientifically valid results for per-neuron specialization patterns in mathematical reasoning.

The good news: layer-level findings (Layer 1 dominance) are still valid. The architecture is consistent across all experiments. We just need to re-do the neuron-level analysis correctly.

**Status**: CRITICAL BUG - REQUIRES IMMEDIATE CORRECTION

---

**Report prepared by**: Claude Code
**Date**: 2025-10-31
**Files analyzed**:
- `bdh.py` (architecture definition)
- `experiments/math_competition/code/analyze_math_layers_optimized.py` (buggy analysis)
- `experiments/arc_training/code/analyze_arc_layers.py` (aggregate analysis)
- `experiments/shakespeare_baseline/models/final_sparsity.json` (aggregate results)
