# Cross-Modal Primitive Analysis

Tests whether BDH learns shared semantic primitives across text, image, and audio modalities.

## Hypothesis

**Layer 0 (or early layers) should learn ~100 universal semantic primitives that ground all three modalities:**
- Same neurons activate for semantically related inputs regardless of modality
- "cat" (text), 🐱 (image), "meow" (audio) → same ~10-20 neurons fire
- Vector space organizes by **meaning**, not **modality**

## When Training Completes

### Quick Test

```bash
cd /home/todd/olympus/models/BDH
source venv/bin/activate

# Analyze the converged model
python analyze_crossmodal_primitives.py \
    --checkpoint experiments/phase1_unified_convergence/runs/convergence_20251102_193943/checkpoints/checkpoint_final.pt \
    --output results/crossmodal_primitives/ \
    --n-samples 50 \
    --layers 0 1 2
```

### What It Does

1. **Loads converged model** from checkpoint
2. **Collects 50 samples** from each modality (text, image, audio)
3. **Captures activations** after ReLU in layers 0, 1, 2
4. **Analyzes:**
   - How many neurons active per modality?
   - How many **unique** neurons across all modalities?
   - Cross-modal overlap (Jaccard similarity)
   - Vector space structure (PCA, t-SNE)

### Expected Output

```
Layer 0 Analysis:
  text  :   412 active neurons
  image :   389 active neurons
  audio :   445 active neurons

Cross-Modal Overlap:
  Union (any modality):        1247 neurons
  Intersection (all):           87 neurons  ← HYPOTHESIS: Should be < 100
  Overlap ratio:               7.0%

Pairwise overlaps:
  text   ∩ image:  134 neurons (Jaccard: 0.201)
  text   ∩ audio:  156 neurons (Jaccard: 0.223)
  image  ∩ audio:  121 neurons (Jaccard: 0.178)
```

### Visualizations

Creates in `results/crossmodal_primitives/`:
- `layer0_tsne.png` - 2D visualization of vector space (color by modality)
- `layer0_pca_variance.png` - How many dimensions needed?
- `layer1_tsne.png`, `layer2_tsne.png` - Same for other layers

### Interpretation

**✅ Hypothesis CONFIRMED if:**
- Intersection (all modalities) < 100 neurons
- High Jaccard similarity (>0.3) between modality pairs
- t-SNE shows semantic clustering (not modality clustering)

**❌ Hypothesis REJECTED if:**
- Thousands of unique neurons across modalities
- Low overlap (<0.1 Jaccard)
- t-SNE shows modality separation (text cluster, image cluster, audio cluster)

**🤔 Interesting Alternative:**
- Primitives appear in **layer 1 or 2** instead of layer 0
- Layer 0 = modality-specific encoders
- Layer 1+ = shared semantic space

## Full Analysis

For comprehensive analysis with more samples:

```bash
python analyze_crossmodal_primitives.py \
    --checkpoint experiments/phase1_unified_convergence/runs/convergence_20251102_193943/checkpoints/checkpoint_final.pt \
    --output results/crossmodal_full/ \
    --n-samples 200 \
    --layers 0 1 2 3 4 \
    --device cuda:0
```

## Comparing Phase 1 vs Phase 2

After Phase 2 (grokking) completes:

```bash
# Phase 1 (convergence only)
python analyze_crossmodal_primitives.py \
    --checkpoint experiments/phase1_unified_convergence/runs/.../checkpoint_final.pt \
    --output results/phase1_crossmodal/

# Phase 2 (after grokking)
python analyze_crossmodal_primitives.py \
    --checkpoint experiments/phase2_grokking_study/runs/.../checkpoint_grokking_detected.pt \
    --output results/phase2_crossmodal/
```

**Question:** Does grokking improve cross-modal alignment?
- Does the intersection neuron count go DOWN (more concentrated)?
- Does Jaccard similarity go UP (better alignment)?
- Does the vector space become more semantically organized?

## Next Steps

If primitives are found:
1. **Identify what each primitive represents** - correlate neuron activation with input features
2. **Test compositionality** - do complex concepts combine primitives?
3. **Ablation studies** - what happens if we zero out primitive neurons?
4. **Cross-lingual extension** - do different languages activate same primitives for same concepts?
