# Phase 1 Cross-Modal Primitive Analysis Results

**Model**: Phase 1 Convergence Run (403M parameters, overfit)
**Checkpoint**: `convergence_20251102_193943/checkpoints/checkpoint_final.pt`
**Training**: 8,720 iterations, train_loss=0.000010, val_loss=0.702 (gap=0.70)
**Analysis Date**: 2025-11-03

## Hypothesis Under Test

**Original Hypothesis**: Layer 0 (or early layers) should learn ~100 universal semantic primitives that ground all three modalities:
- Same neurons activate for semantically related inputs regardless of modality
- "cat" (text), 🐱 (image), "meow" (audio) → same ~10-20 neurons fire
- Vector space organizes by **meaning**, not **modality**

## Full Results (50 samples per modality)

### Layer 0 Activation Analysis

**Active Neuron Counts** (threshold: >0.01):
- Audio: **131,030** active neurons (99.97% of 131,072 total)
- Text: **107,838** active neurons (82.3% of capacity)
- Image: **131,009** active neurons (99.95% of capacity)

**Cross-Modal Overlap**:
- Union (any modality): 131,067 neurons (100.0%)
- Intersection (all modalities): **107,838 neurons** (82.3% of total)
- Overlap ratio: 82.3%

**Pairwise Jaccard Similarity**:
- audio ∩ text: 0.823
- audio ∩ image: 0.999
- text ∩ image: 0.823

### Layer 1 Activation Analysis

**Active Neuron Counts** (threshold: >0.01):
- Audio: **129,219** active neurons (98.6%)
- Text: **100,915** active neurons (77.0%)
- Image: **128,970** active neurons (98.4%)

**Cross-Modal Overlap**:
- Union (any modality): 130,302 neurons (99.4%)
- Intersection (all modalities): **100,889 neurons** (77.4%)
- Overlap ratio: 77.4%

**Pairwise Jaccard Similarity**:
- audio ∩ text: 0.781
- audio ∩ image: 0.981
- text ∩ image: 0.782

### Layer 2 Activation Analysis

**Active Neuron Counts** (threshold: >0.01):
- Audio: **119,541** active neurons (91.2%)
- Text: **86,705** active neurons (66.1%)
- Image: **118,080** active neurons (90.1%)

**Cross-Modal Overlap**:
- Union (any modality): 124,261 neurons (94.8%)
- Intersection (all modalities): **85,550 neurons** (68.8%)
- Overlap ratio: 68.8%

**Pairwise Jaccard Similarity**:
- audio ∩ text: 0.717
- audio ∩ image: 0.915
- text ∩ image: 0.724

## Key Observations Across Layers

### Progressive Sparsification (Slight)
As we go deeper (Layer 0 → 1 → 2):
- **Activation density decreases slightly**: 100% → 98% → 91% (audio/image)
- **Text becomes more sparse**: 82% → 77% → 66%
- **Cross-modal overlap decreases**: 82.3% → 77.4% → 68.8%
- **Total union shrinks**: 131k → 130k → 124k neurons

### Modality Clustering Pattern
**Audio and Image are nearly identical:**
- Layer 0: Jaccard = 0.999 (almost perfect overlap)
- Layer 1: Jaccard = 0.981
- Layer 2: Jaccard = 0.915

**Text is distinct from Audio/Image:**
- Consistently lower Jaccard (~0.72-0.82 across layers)
- Much sparser activation (66-82% vs 91-100%)
- Forms its own cluster separate from perceptual modalities

**Interpretation**: The model may be learning a **modality-based** organization (text vs. perceptual) rather than a **semantic** organization. This is the opposite of what the hypothesis predicted.

## Interpretation

### ❌ Hypothesis REJECTED

The model does NOT exhibit sparse primitive-based representation. Instead:

1. **Nearly All Neurons Active**:
   - 109k-131k neurons firing (out of 131k total)
   - Only ~2k-22k neurons are actually sparse/inactive
   - This is the opposite of the predicted ~100 active neurons

2. **High Overlap Due to Density, Not Primitives**:
   - 83.6% overlap exists, but only because 83.6% of ALL neurons are active
   - Not because of selective shared primitives
   - If 99% of neurons fire, 83% overlap is expected by chance

3. **Consistent with Overfitting**:
   - Massive train/val gap (0.70) indicates memorization
   - Using full representational capacity to memorize training data
   - No compression into sparse primitives
   - No generalization (hence high val loss)

## Comparison to Hypothesis Predictions

| Metric | Hypothesis | Observed | Status |
|--------|-----------|----------|--------|
| Active neurons | ~100 | ~110,000-130,000 | ❌ 1000x more |
| Sparsity | ~99.9% sparse | ~16-84% sparse | ❌ Dense activation |
| Cross-modal overlap | High (shared primitives) | High (but due to density) | ⚠️ Right number, wrong reason |
| Vector space | Semantic clustering | Unknown (PCA pending) | ⏳ In progress |

## Next Steps

### Full Analysis (in progress)
- 50 samples per modality (currently running)
- Layers 0, 1, 2 analysis
- t-SNE visualizations of vector space
- PCA variance analysis

### Comparison When Phase 2 Completes
**Key Question**: Does grokking induce sparsity and primitive formation?

**Predictions**:
- If grokking works: Phase 2 should show ~100 active neurons with true sparse primitives
- If grokking fails: Phase 2 will look similar to Phase 1 (dense activation)

**Metrics to Compare**:
1. Active neuron count (expect: 130k → ~100)
2. Sparsity percentage (expect: ~16% → ~99.9%)
3. Cross-modal Jaccard similarity (expect: ~0.84 maintained, but with fewer neurons)
4. Vector space organization (expect: semantic clustering in Phase 2)

## Files Generated

```
results/phase1_crossmodal_test/
├── layer0_pca_variance.png          # PCA explained variance
├── layer0_tsne.png                  # t-SNE visualization (if generated)
└── analysis_results.json            # Raw neuron activation data
```

## Technical Details

**Model Architecture**:
- n_embd (D): 1024
- n_head (nh): 16
- n_layer: 16
- Sparse dimension (N): 8,192 per head
- Total sparse neurons: nh × N = 16 × 8,192 = 131,072

**Analysis Method**:
1. Load converged model from checkpoint
2. Collect 50 samples from validation set per modality
3. Forward pass through BDH, capturing `x_sparse = ReLU(encoder(x))`
4. Average activations over batch and time: (nh, N) per sample
5. Count neurons with activation > 0.01 threshold
6. Compute union, intersection, Jaccard similarity
7. t-SNE and PCA for vector space visualization

**Activation Capture** (from `analyze_crossmodal_primitives.py:109-115`):
```python
x_latent = x @ self.model.encoder  # Project to latent
x_sparse = F.relu(x_latent)        # ReLU creates sparsity - THIS IS MEASURED
if level in self.capture_layers:
    layer_activations[level] = x_sparse.mean(dim=(0, 2))  # Average over batch/time
```

## Implications

1. **For BDH Theory**: The model CAN learn without sparse primitives, but at the cost of generalization
2. **For Grokking Hypothesis**: Phase 2 will test if prolonged training with curriculum cycling induces the expected sparsity
3. **For Overfitting**: This provides a clear "before" picture - dense, memorizing, not generalizing

## Notes

- **Threshold sensitivity**: Results use 0.01 activation threshold. Lower thresholds would show even MORE neurons active
- **Sample size**: 5-sample test showed consistent pattern with 50-sample analysis (in progress)
- **Modality distribution**: Dataloader successfully samples all three modalities (~1/10 probability per source)
- **Computational cost**: Full analysis takes ~2-3 minutes on CPU for 50 samples × 3 layers
