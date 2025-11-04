# Phase 2 Partial Grokking Analysis - Comparison with Phase 1

**Date**: 2025-11-03
**Phase 2 Checkpoint**: `near_grokking_iter_11450_score_2.pt` (2/5 grokking criteria met)
**Phase 1 Baseline**: `checkpoint_final.pt` (fully overfit, 0.70 val gap)

## Executive Summary

**Key Finding**: The partially grokked model (2/5 criteria) shows **NO trend towards sparse primitive representation**. Both models exhibit dense activation patterns with ~87k-131k neurons active per layer (66-100% of capacity). The hypothesis that grokking induces sparsification is **NOT supported** by this data.

## Detailed Layer-by-Layer Comparison

### Layer 0 Analysis

| Metric | Phase 1 (Overfit) | Phase 2 (2/5 Grokking) | Change |
|--------|-------------------|------------------------|--------|
| **Audio active neurons** | 131,030 (99.97%) | 131,068 (100%) | +38 neurons (+0.03%) |
| **Text active neurons** | 107,838 (82.3%) | 116,471 (88.9%) | +8,633 neurons (**+7%**) |
| **Image active neurons** | 131,009 (99.95%) | 131,071 (100%) | +62 neurons (+0.05%) |
| **Union (any modality)** | 131,067 | 131,072 | +5 neurons |
| **Intersection (all)** | 107,838 (82.3%) | 116,471 (88.9%) | +8,633 neurons (**+6.6%**) |
| **audio ∩ image Jaccard** | 0.999 | 1.000 | +0.001 |
| **audio ∩ text Jaccard** | 0.823 | 0.889 | +0.066 |
| **image ∩ text Jaccard** | 0.823 | 0.889 | +0.066 |

**Interpretation**:
- Text became MORE dense (+7%), not sparser
- Audio and image remain at 100% activation (fully dense)
- Cross-modal overlap INCREASED from 82.3% → 88.9%

### Layer 1 Analysis

| Metric | Phase 1 (Overfit) | Phase 2 (2/5 Grokking) | Change |
|--------|-------------------|------------------------|--------|
| **Audio active neurons** | 129,219 (98.6%) | 129,108 (98.5%) | -111 neurons (-0.1%) |
| **Text active neurons** | 100,915 (77.0%) | 101,092 (77.1%) | +177 neurons (+0.1%) |
| **Image active neurons** | 128,970 (98.4%) | 128,239 (97.8%) | -731 neurons (-0.6%) |
| **Union (any modality)** | 130,302 | 130,232 | -70 neurons |
| **Intersection (all)** | 100,889 (77.4%) | 101,091 (77.6%) | +202 neurons (+0.2%) |
| **audio ∩ image Jaccard** | 0.981 | 0.976 | -0.005 |
| **audio ∩ text Jaccard** | 0.781 | 0.783 | +0.002 |
| **image ∩ text Jaccard** | 0.782 | 0.788 | +0.006 |

**Interpretation**:
- Minimal change in activation patterns
- Text still uses ~77% of neurons (not sparse)
- Cross-modal overlap remains stable at ~77.6%

### Layer 2 Analysis

| Metric | Phase 1 (Overfit) | Phase 2 (2/5 Grokking) | Change |
|--------|-------------------|------------------------|--------|
| **Audio active neurons** | 119,541 (91.2%) | 116,602 (89.0%) | -2,939 neurons (-2.2%) |
| **Text active neurons** | 86,705 (66.1%) | 87,278 (66.6%) | +573 neurons (+0.5%) |
| **Image active neurons** | 118,080 (90.1%) | 120,833 (92.2%) | +2,753 neurons (+2.1%) |
| **Union (any modality)** | 124,261 | 123,388 | -873 neurons |
| **Intersection (all)** | 85,550 (68.8%) | 87,112 (70.6%) | +1,562 neurons (**+1.8%**) |
| **audio ∩ image Jaccard** | 0.915 | 0.925 | +0.010 |
| **audio ∩ text Jaccard** | 0.717 | 0.747 | +0.030 |
| **image ∩ text Jaccard** | 0.724 | 0.721 | -0.003 |

**Interpretation**:
- Text became slightly MORE dense (+0.5%)
- Audio became slightly less dense (-2.2%), but still uses 89% of neurons
- Cross-modal overlap INCREASED from 68.8% → 70.6%
- Image became MORE dense (+2.1%)

## Key Findings Across All Layers

### 1. NO Evidence of Sparsification

**Hypothesis Prediction**: Grokking should induce sparse primitive representation (~100 active neurons)

**Observed Reality**:
- Layer 0: 87k-131k active neurons (66-100%)
- Layer 1: 101k-130k active neurons (77-99%)
- Layer 2: 87k-123k active neurons (67-92%)

**Verdict**: ❌ **REJECTED** - Both models use nearly full capacity

### 2. Text Became MORE Dense, Not Less

| Layer | Phase 1 Text Density | Phase 2 Text Density | Change |
|-------|---------------------|---------------------|--------|
| Layer 0 | 82.3% | 88.9% | **+7% more dense** |
| Layer 1 | 77.0% | 77.1% | +0.1% more dense |
| Layer 2 | 66.1% | 66.6% | +0.5% more dense |

**Interpretation**: The opposite of what we expected. Text representations are becoming DENSER during partial grokking, not sparser.

### 3. Modality Clustering Persists

**Phase 1 Pattern**: Audio ≈ Image (Jaccard 0.92-1.00), both distinct from Text
**Phase 2 Pattern**: Audio ≈ Image (Jaccard 0.93-1.00), both distinct from Text

**Interpretation**: No change in the modality-based organization. The model still clusters by input type (text vs. perceptual) rather than semantic meaning.

### 4. Cross-Modal Overlap INCREASED

| Layer | Phase 1 Overlap | Phase 2 Overlap | Change |
|-------|----------------|----------------|--------|
| Layer 0 | 82.3% | 88.9% | **+6.6%** |
| Layer 1 | 77.4% | 77.6% | +0.2% |
| Layer 2 | 68.8% | 70.6% | **+1.8%** |

**Interpretation**: If anything, the model is using MORE shared neurons across modalities, not fewer. This is the opposite of selective sparse primitives.

## Comparison to Hypothesis Predictions

| Metric | Hypothesis | Phase 1 (Overfit) | Phase 2 (2/5 Grokking) | Status |
|--------|-----------|-------------------|------------------------|--------|
| Active neurons (Layer 0) | ~100 | ~107k-131k | ~116k-131k | ❌ **1000x too many** |
| Sparsity | ~99.9% sparse | ~17-83% sparse | ~11-89% sparse | ❌ **Dense activation** |
| Text density trend | Should decrease | 82.3% → 66.1% | 88.9% → 66.6% | ❌ **Increased at L0** |
| Cross-modal overlap | High (shared primitives) | High (but due to density) | Even higher (still due to density) | ⚠️ Right number, wrong reason |
| Modality clustering | Should reduce | Strong (audio≈image) | Strong (audio≈image) | ❌ **No change** |

## Implications

### 1. Grokking Does NOT Induce Sparsity (Yet?)

At 2/5 grokking criteria:
- ✅ Gap collapse achieved
- ✅ Plateau drop achieved
- ❌ NO sparsification observed
- ❌ NO primitive formation observed

**Possible interpretations**:
1. **Needs more grokking**: Perhaps 3/5, 4/5, or 5/5 criteria are required for sparsity
2. **BDH doesn't naturally compress**: The architecture may not have an intrinsic bias towards sparse representations
3. **Hypothesis is incorrect**: Multimodal grounding may not work through sparse primitives

### 2. Text Representations Are EXPANDING, Not Compressing

The 7% increase in Layer 0 text density suggests:
- Model is using MORE neurons to represent text patterns
- NOT moving towards compact, reusable primitives
- May be learning more diverse text representations

This is the **opposite** of what compression/generalization should look like.

### 3. Modality Clustering Remains Dominant

The persistent audio≈image clustering (Jaccard 0.92-1.00) indicates:
- Model organizes by **input modality**, not **semantic meaning**
- No evidence of cross-modal semantic primitives
- Text remains isolated from perceptual modalities

### 4. Cross-Modal Overlap INCREASED

The 6.6% increase in Layer 0 overlap is concerning:
- More neurons are now active across all modalities
- Suggests LESS specialization, not more
- Opposite of sparse primitive hypothesis

## Next Steps

### Immediate Analysis Needed

1. **Test higher grokking levels**:
   - Wait for 3/5, 4/5, or 5/5 criteria checkpoints
   - Check if full grokking induces sparsity
   - Hypothesis: sparsity may only emerge at 4-5/5 criteria

2. **Analyze intermediate checkpoints**:
   - Test checkpoints at 1/5 criteria (earlier in training)
   - Check if density is INCREASING or DECREASING over time
   - Determine trend direction

3. **Layer-wise progression analysis**:
   - Do deeper layers (3-15) show different patterns?
   - Is sparsification happening in later layers?

### Hypothesis Refinement Needed

**Current Status**: ❌ **Hypothesis NOT supported at 2/5 grokking**

**Three possible paths forward**:

1. **Path A: Full grokking required**
   - Hypothesis: Sparse primitives only emerge at 4-5/5 criteria
   - Test: Analyze 5/5 checkpoint when training completes
   - If fails: Move to Path B or C

2. **Path B: Architecture modification needed**
   - Hypothesis: BDH needs explicit sparsity regularization (L1 penalty on encoder)
   - Test: Retrain with L1 penalty on `x_sparse` activations
   - Prediction: Sparsity emerges but may hurt performance

3. **Path C: Hypothesis is incorrect**
   - Hypothesis: Multimodal grounding doesn't use sparse primitives
   - Alternative: Distributed representations across most neurons
   - Implication: Need new mechanistic explanation for cross-modal learning

## Technical Details

**Model Architecture**:
- n_embd (D): 1024
- n_head (nh): 16
- n_layer: 16
- Sparse dimension (N): 8,192 per head
- Total sparse neurons: nh × N = 16 × 8,192 = 131,072

**Phase 2 Training Status** (at checkpoint):
- Iteration: 11,450
- Grokking score: 2/5 (gap_collapse + plateau_drop)
- Train loss: ~2.61
- Val loss: ~0.71
- Gap: ~-1.90

**Analysis Method**:
1. Load checkpoint from Phase 2 run
2. Collect 50 samples per modality from validation set
3. Forward pass through BDH, capturing `x_sparse = ReLU(encoder(x))`
4. Average activations over batch and time: (nh, N) per sample
5. Count neurons with activation > 0.01 threshold
6. Compute union, intersection, Jaccard similarity
7. PCA for vector space visualization

**Activation Capture**:
```python
x_latent = x @ self.model.encoder  # Project to latent
x_sparse = F.relu(x_latent)        # ReLU creates sparsity - THIS IS MEASURED
if level in self.capture_layers:
    layer_activations[level] = x_sparse.mean(dim=(0, 2))  # Average over batch/time
```

## Files Generated

```
results/phase2_neargrok_iter11450/
├── layer0_pca_variance.png
├── layer1_pca_variance.png
├── layer2_pca_variance.png
└── analysis_results.json            # Raw neuron activation data
```

## Conclusion

**The partially grokked model (2/5 criteria) shows NO evidence of sparse primitive formation**.

Key observations:
- ❌ Dense activation persists (66-100% of neurons active)
- ❌ Text became MORE dense (+7% at Layer 0)
- ❌ Cross-modal overlap INCREASED (+6.6% at Layer 0)
- ❌ Modality clustering unchanged (audio≈image, text separate)
- ❌ No trend towards ~100 sparse primitives

**Verdict**: At 2/5 grokking criteria, the model behaves essentially the same as the overfit baseline. We need to:
1. Wait for higher grokking scores (3/5, 4/5, 5/5) to test if full grokking induces sparsity
2. Consider that the BDH architecture may not naturally compress into sparse primitives
3. Be prepared to revise the hypothesis if 5/5 grokking also shows dense activation

The experiment continues...
