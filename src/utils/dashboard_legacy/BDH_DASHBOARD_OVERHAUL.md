# BDH Dashboard Overhaul - Post-Transformer Understanding

**Date**: 2025-11-09
**Context**: After creating `TRANSFORMER_VS_BDH.md`, we now understand BDH is fundamentally different from Transformers. Dashboard needs complete overhaul.

---

## Critical Misunderstandings in Current Dashboard

### 1. **"Layer" Terminology** ❌

**Current (WRONG)**:
- Dashboard refers to "Layer 0", "Layer 1", "Layer 12", etc.
- Implies separate parameter sets like Transformers
- Visualizes as if each layer has unique weights

**Correct (BDH)**:
- "Iteration 0", "Iteration 1", "Iteration 12"
- ALL iterations share the SAME encoder/decoder/attention parameters
- Visualize as iterations through shared transformation

**Files to fix**:
- `components/live_viz_3d.py` - Line 34: "Layer-by-layer neuron inspection"
- `components/live_metrics.py` - All "layer" references
- `components/layer_viz.py` - Entire file name and implementation
- `pages/experiment_detail.py` - Layer selection sliders

### 2. **Attention Head Visualization** ❌

**Current (WRONG)**:
- Shows attention heads as "parallel specialists" (Transformer pattern)
- Implies different heads learn different patterns
- Visualizes head outputs as independent features

**Correct (BDH)**:
- Heads are **dimensional partitions**, not parallel specialists
- Primarily for numerical stability (LayerNorm per head)
- Visualize as dimensional organization, not specialization

**Files to fix**:
- `components/live_viz_3d.py` - Attention head visualization
- `components/live_metrics.py` - Attention metrics interpretation

### 3. **"Layer 0 Constraint" Concept** ⚠️

**Current (PARTIALLY WRONG)**:
- Treats Layer 0 as separate from other layers
- Implies you can freeze Layer 0 independently
- Shows "brainstem bottleneck" as isolated module

**Correct (BDH)**:
- Layer 0 constraint (`layer0_topk`) affects Iteration 0 ONLY
- Constraint applies to shared encoder at iteration 0
- Cannot freeze "Layer 0" - it shares parameters with all iterations
- Visualize as: "Iteration 0 sparsity constraint on shared encoder"

**Files to fix**:
- `components/live_viz_3d.py` - Lines 77-79: Pedagogy primitive interpretation
- `components/experiment_config.py` - Configuration description
- Documentation explaining what layer0_topk actually does

### 4. **Context Window / Block Size** ❌

**Current (WRONG)**:
- Describes block_size as "context window" (Transformer term)
- Implies BDH has memory limit like Transformers
- Shows "tokens in context window" as if it's a hard limit

**Correct (BDH)**:
- block_size is **training batch parameter**, NOT memory limit
- BDH has unlimited sequence length via recurrent Hebbian state
- Visualize as: "Training batch size: 256 chars per gradient update"
- Show: "Hebbian state: Persistent across unlimited sequence"

**Files to fix**:
- `components/experiment_config.py` - block_size description
- `pages/experiment_detail.py` - Configuration display
- README.md - All block_size references

### 5. **Iteration-Depth Specialization** ⚠️

**Current (MISSING/INCOMPLETE)**:
- No clear visualization of how iterations specialize
- Doesn't show residual accumulation creating different inputs
- Missing: Why same transformation produces different behaviors

**Correct (BDH)**:
- Iteration 0 sees: Raw embeddings
- Iteration 1 sees: Raw + Iteration 0 output (richer)
- Iteration 6 sees: Raw + 6 iterations of accumulated processing (very rich)
- Specialization emerges from INPUT COMPLEXITY, not parameter differences

**Need to add**:
- Visualization of residual accumulation per iteration
- Input complexity metrics per iteration
- Activation magnitude by iteration depth (what we track in training)

**Files to create/modify**:
- NEW: `components/iteration_depth_viz.py` - Show residual accumulation
- `components/live_metrics.py` - Add iteration-depth specialization section

### 6. **Hebbian Learning Visualization** ❌

**Current (MISSING)**:
- No visualization of Hebbian state evolution
- No attention matrix heatmaps showing strengthening
- No co-activation pattern tracking

**Correct (BDH)**:
- Attention state IS the learned memory (not external KV-cache)
- Show: `xy_sparse = x_sparse * y_sparse` strengthening over time
- Track: Which patterns co-activate frequently
- Visualize: Attention matrix evolving during training

**Need to add**:
- Hebbian state heatmap (attention matrix visualization)
- Co-activation tracking per iteration
- Synaptic strengthening over training time
- Compare: Early training vs late training attention patterns

**Files to create**:
- NEW: `components/hebbian_viz.py` - Attention state evolution
- NEW: `components/coactivation_tracker.py` - Pattern strengthening

---

## Required Dashboard Changes

### Phase 1: Terminology Fixes (CRITICAL - Do First)

**Goal**: Stop using Transformer terminology everywhere

1. **Global Search & Replace**:
   ```bash
   # In all dashboard files
   sed -i 's/Layer /Iteration /g' src/utils/dashboard/**/*.py
   sed -i 's/layer /iteration /g' src/utils/dashboard/**/*.py
   sed -i 's/context window/block size (training batch)/g' src/utils/dashboard/**/*.py
   ```

2. **Update UI Labels**:
   - "Layer Selection" → "Iteration Selection"
   - "Layer 0 Constraint" → "Iteration 0 Sparsity (layer0_topk)"
   - "Layers: 6" → "Iterations: 6 (through shared encoder)"
   - "Context Window: 256" → "Block Size: 256 chars/batch"

3. **Rename Files**:
   - `layer_viz.py` → `iteration_viz.py`
   - Update all imports

### Phase 2: Architecture Visualization Overhaul

**Goal**: Show shared parameters, not separate layers

**Current 3D visualization**:
```
[Layer 0 neurons] → [Layer 1 neurons] → [Layer 2 neurons] → ...
     ↓                    ↓                    ↓
  Weights₀           Weights₁             Weights₂
```

**Correct BDH visualization**:
```
                    Shared Encoder/Decoder
                           ↓
Input → [Iter 0] → residual → [Iter 1] → residual → [Iter 2] → ...
          ↓                      ↓                      ↓
      Same θ                Same θ                  Same θ
      (Different input)    (Richer input)      (Very rich input)
```

**Implementation**:
- `components/live_viz_3d.py`:
  - Show ONE encoder/decoder box (not N boxes)
  - Show iterations as loops through same transformation
  - Visualize residual connections accumulating
  - Color-code by input complexity (darker = more accumulated info)

### Phase 3: Iteration-Depth Specialization Metrics

**Goal**: Show WHY iterations specialize despite shared parameters

**New metrics to track**:
```python
{
    # Per-iteration input complexity
    "iteration_0_input_norm": ...,  # Just embeddings
    "iteration_6_input_norm": ...,  # Embeddings + 6 residuals
    "iteration_11_input_norm": ..., # Embeddings + 11 residuals

    # Per-iteration activation patterns
    "iteration_0_activation_mean": ...,
    "iteration_6_activation_mean": ...,

    # Per-iteration sparsity
    "iteration_0_sparsity": ...,
    "iteration_6_sparsity": ...,
}
```

**Dashboard visualization**:
- Line chart: Activation magnitude by iteration depth over training
- Heatmap: Which iterations activate for different input types
- Scatter: Input complexity vs activation strength per iteration

**Files to create**:
- NEW: `components/iteration_depth_metrics.py`
- MODIFY: `components/live_metrics.py` - Add iteration depth section

### Phase 4: Hebbian Learning Visualization

**Goal**: Show attention state evolution (the actual learning)

**Visualizations needed**:

1. **Attention Matrix Heatmap**:
   - Show attention state at iteration N
   - Color intensity = synaptic strength
   - Animation: Show evolution over training time
   - Side-by-side: Iter 1000 vs Iter 50000

2. **Co-activation Patterns**:
   - Which neurons activate together frequently?
   - Track: `xy_sparse = x_sparse * y_sparse` products
   - Show: Strengthening over time

3. **Hebbian Learning Rate**:
   - What % of updates come from Hebbian vs gradient descent?
   - Track: Hebbian contribution to parameter changes
   - Visualize: Dual learning dynamics

**Files to create**:
- NEW: `components/hebbian_viz.py`
- NEW: `components/attention_state_heatmap.py`

### Phase 5: Block Size vs Context Clarification

**Goal**: Stop confusing block_size with context window

**Current UI** (WRONG):
```
Context Window: 256 tokens
Model can process up to 256 tokens at once
```

**Correct UI**:
```
Training Configuration:
  - Block Size: 256 characters per training batch
  - Sequence Length: Unlimited (recurrent Hebbian state)
  - Memory: Fixed-size attention matrix (not sequence-dependent)

Inference Configuration:
  - Can process arbitrarily long sequences
  - Hebbian state maintains context across entire sequence
  - No hard token limit (unlike Transformers)
```

**Files to modify**:
- `components/experiment_config.py` - Add clarifying tooltips
- `pages/experiment_detail.py` - Rewrite configuration display
- README.md - Update all block_size descriptions

---

## New Dashboard Components Needed

### 1. Iteration Depth Specialization Viewer

**File**: `components/iteration_depth_specialization.py`

**Features**:
- Line chart: Activation magnitude by iteration (0-11)
- Dropdown: Select input type (philosophy text, CS discussion, simple text)
- Heatmap: Iteration × Input Type → Activation strength
- Statistical test: Does iteration N specialize for input type X?

**Use case**: Test hypothesis that mid-iterations (6-8) activate more for complex abstract reasoning

### 2. Hebbian State Evolution Viewer

**File**: `components/hebbian_evolution.py`

**Features**:
- Attention matrix heatmap (evolves over training)
- Slider: Select training iteration (0 → max_iters)
- Side-by-side: Early vs Late training comparison
- Highlight: Which connections strengthened most

**Use case**: Visualize synaptic strengthening over training time

### 3. Shared Parameter Inspector

**File**: `components/shared_params_inspector.py`

**Features**:
- Show encoder/decoder weight matrices
- Overlay: How same weights are used at different iterations
- Animation: Input flowing through multiple iterations
- Highlight: Which weights activate for iteration N

**Use case**: Demonstrate that ALL iterations share parameters

### 4. Residual Accumulation Flow

**File**: `components/residual_flow.py`

**Features**:
- Sankey diagram: Information flow through iterations
- Show: Raw embedding + Iter 0 output + Iter 1 output + ...
- Color intensity: Information content at each stage
- Interactive: Click iteration to see its input composition

**Use case**: Show why later iterations see richer inputs despite shared parameters

---

## Documentation Updates Needed

### 1. Dashboard README

**Current**: Assumes Transformer knowledge
**Needed**: BDH-specific guide referencing `TRANSFORMER_VS_BDH.md`

**New sections**:
- "Understanding BDH vs Transformers"
- "Why 'Iterations' not 'Layers'"
- "Hebbian Learning Visualization Guide"
- "Iteration-Depth Specialization Explained"

### 2. Tooltips and Help Text

**Add interactive help**:
- Hover over "Iteration 6" → "6th pass through shared encoder (not separate layer)"
- Hover over "Block Size" → "Training batch size, NOT context window limit"
- Hover over "Attention Heads" → "Dimensional partitions for LayerNorm, not parallel specialists"

### 3. Quick Start Guide

**Add**:
- "If you're coming from Transformers, read this first..."
- Link to `TRANSFORMER_VS_BDH.md`
- Common misconceptions and corrections

---

## Implementation Priority

### Priority 1: Critical Terminology (TODAY)
1. Global search/replace: "Layer" → "Iteration"
2. Update all UI labels
3. Add tooltips clarifying block_size vs context window
4. Fix architecture visualization to show shared parameters

### Priority 2: Iteration-Depth Metrics (NEXT WEEK)
1. Create `iteration_depth_specialization.py` component
2. Add iteration-depth tracking to training scripts
3. Visualize activation by iteration depth

### Priority 3: Hebbian Visualization (WEEK 2)
1. Create `hebbian_evolution.py` component
2. Add attention state tracking to training
3. Heatmap visualization of synaptic strengthening

### Priority 4: Educational Improvements (WEEK 3)
1. Add comprehensive tooltips
2. Create dashboard README referencing BDH docs
3. Add "Common Misconceptions" section
4. Interactive tutorials

---

## Metrics We SHOULD Track (But Currently Don't)

### Iteration-Depth Specialization

```python
# Track these in training scripts
for iteration in range(n_layer):
    metrics[f"iteration_{iteration}_input_norm"] = input_norm
    metrics[f"iteration_{iteration}_activation_mean"] = activation.mean()
    metrics[f"iteration_{iteration}_activation_max"] = activation.max()
    metrics[f"iteration_{iteration}_sparsity"] = (activation > threshold).float().mean()
```

### Hebbian State Evolution

```python
# Track attention matrix properties
metrics["attention_state_norm"] = torch.norm(attention_matrix)
metrics["attention_state_sparsity"] = (attention_matrix.abs() < 0.01).float().mean()
metrics["strongest_connections"] = attention_matrix.topk(100).indices  # Top 100 connections
```

### Residual Accumulation

```python
# Track information accumulation
for iteration in range(n_layer):
    metrics[f"iteration_{iteration}_residual_contribution"] = residual_norm / total_norm
```

---

## Testing Plan

### Visual Regression Tests

1. **Architecture Visualization**:
   - Before: Shows N separate layer boxes
   - After: Shows 1 shared encoder box with iteration loops
   - Test: Screenshot comparison

2. **Terminology**:
   - Before: "Layer 6 of 12"
   - After: "Iteration 6 of 12 (shared encoder)"
   - Test: String search for "layer" in UI

3. **Block Size Display**:
   - Before: "Context Window: 256"
   - After: "Block Size: 256 chars/batch"
   - Test: Configuration panel inspection

### Functional Tests

1. **Iteration Selection**:
   - Select "Iteration 6"
   - Verify: Shows activation for 6th pass through shared encoder
   - Verify: Does NOT imply separate parameters

2. **Hebbian State**:
   - Load checkpoint
   - View attention matrix
   - Verify: Shows synaptic strengths
   - Verify: Evolution over training time

---

## Questions to Resolve

### 1. How to Visualize Shared Parameters?

**Options**:
- A) Show one encoder box with "×12" label (compact)
- B) Show encoder once, then iteration loop diagram (clear but verbose)
- C) Animation showing same weights used repeatedly (interactive but slow)

**Recommendation**: Option B for clarity

### 2. Iteration-Depth Metrics: Which Iterations to Track?

**Current**: Track iterations [0, 3, 6, 9, 11]
**Why**: Early, mid, deep, final

**Alternative**: Track all 12 iterations
**Tradeoff**: More data, but 5× storage

**Recommendation**: Start with [0, 3, 6, 9, 11], add option to track all

### 3. Hebbian State Heatmap: Full Matrix or Subsampled?

**Problem**: 1024×1024 attention matrix is huge
**Options**:
- A) Show full matrix (slow, memory-intensive)
- B) Show top-K connections only (fast, but incomplete)
- C) Subsample (e.g., every 10th neuron)

**Recommendation**: Option B with toggle to view full matrix

---

## Success Metrics

**Dashboard overhaul is successful when**:

1. ✅ Zero references to "layers" (only "iterations")
2. ✅ Architecture visualization shows shared parameters
3. ✅ Block size correctly described as training batch size
4. ✅ Iteration-depth specialization visualized
5. ✅ Hebbian state evolution displayed
6. ✅ User can understand BDH WITHOUT Transformer background
7. ✅ All tooltips reference BDH-specific concepts
8. ✅ README links to `TRANSFORMER_VS_BDH.md`

---

## Related Documents

- `TRANSFORMER_VS_BDH.md` - Architectural differences
- `DASHBOARD_BDH_METRICS_UPDATE.md` - Previous metrics update (pre-understanding)
- `ARCHITECTURE_CHANGES.md` - Past dashboard changes
- `CODE_CLEANUP_NEEDED.md` - Technical debt

---

**Next Steps**: Discuss implementation approach with user before starting work.
