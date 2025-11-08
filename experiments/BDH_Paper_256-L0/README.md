# BDH_Paper_256-L0: Layer 0 Bottleneck Experiment

**Status**: 🔵 Design Phase
**Created**: 2025-11-07
**Hypothesis**: Constraining Layer 0 to exactly 256 active neurons will force the formation of reusable primitives

---

## Research Question

**Does enforcing a hard 256-neuron bottleneck at Layer 0 accelerate primitive formation and improve compositional learning compared to unconstrained activation?**

## Hypothesis

**Primary Hypothesis**:
- By constraining Layer 0 to activate only the top-k=256 neurons (out of 1024), we create a "brainstem bottleneck" that forces the model to:
  1. Develop a fixed vocabulary of 256 reusable primitives
  2. Route all information through these primitives
  3. Build higher-layer representations compositionally from this primitive set

**Predicted Outcomes**:
1. **Faster convergence**: Bottleneck forces specialization earlier
2. **Lower cross-entropy loss**: Better compression through primitive reuse
3. **Higher Layer 0 activation density**: Consistent use of all 256 neurons
4. **Improved generalization**: Compositional representations transfer better
5. **Clearer layer specialization**: Higher layers build on stable primitives

**Comparison to Control** (BDH_Paper_500M):
- Control allows ~300-400 active neurons on Layer 0 (no constraint)
- This experiment: Exactly 256 active neurons on Layer 0 (hard constraint via top-k)
- All other parameters identical

---

## Experimental Design

### Architecture

**Model**: 403M parameter BDH with Layer 0 top-k constraint

```
Layer 0:  1024D with top-k=256 activation (CONSTRAINED)
Layers 1-15: 1024D unconstrained (normal ReLU)
Attention: 16 heads per layer
Vocab: 256 (byte-level)
Block size: 256 tokens
```

**Key Implementation**:
```python
# In forward pass, after Layer 0 Hebbian update:
if layer_idx == 0:
    # Apply top-k constraint: only keep top 256 activations
    x_sparse = apply_topk_constraint(x_sparse, k=256)
```

### Training Configuration

**Identical to BDH_Paper_500M except for Layer 0 constraint**:

| Parameter | Value | Notes |
|-----------|-------|-------|
| Learning rate | 1e-4 | Same as control |
| Batch size | 1 | Per-instance training |
| Block size | 256 | Same as control |
| Max iterations | 100,000 | Match control |
| Optimizer | AdamW | Same as control |
| Weight decay | 0.01 | Same as control |
| Device | cuda:1 | Parallel to control (cuda:0) |
| Checkpoint frequency | 1000 iters | Same as control |

**Layer 0 Constraint**:
- `k = 256` (exact bottleneck size)
- Applied after ReLU but before attention
- Only affects Layer 0, layers 1-15 unconstrained

### Dataset: Three-Phase Liberal Education Curriculum

**Identical curriculum to control experiment**:

#### Phase 1: Foundations (40% of training)
- **Objective**: Build literacy and numeracy primitives
- **Level 0**: Phonics, syllables, simple arithmetic
- **Level 1**: Vocabulary, grammar, math operations
- **Level 2**: Sentence structure, word problems, logic

#### Phase 2: Liberal Arts (35% of training)
- **Objective**: Cross-domain reasoning and transfer
- **Level 3**: Philosophy, history, literature analysis
- **Level 4**: Scientific reasoning, programming concepts
- **Level 5**: Creative writing, ethical reasoning

#### Phase 3: Advanced Synthesis (25% of training)
- **Objective**: Multi-domain integration
- **Level 6**: Cross-disciplinary problems
- **Advanced**: Research-level reasoning

**Dataset Reuse**:
- Symlink to `../BDH_Paper_500M/data/` (identical curriculum)
- Phase 1: 40,000 iterations
- Phase 2: 35,000 iterations
- Phase 3: 25,000 iterations
- Total: 100,000 iterations

---

## Success Criteria

### Primary Metrics

1. **Convergence Speed**:
   - ✅ Success: Reaches baseline loss 20% faster than control
   - ⚠️ Partial: Reaches baseline loss in same time
   - ❌ Failure: Slower convergence than control

2. **Final Loss**:
   - ✅ Success: Lower final cross-entropy than control by ≥5%
   - ⚠️ Partial: Within 5% of control
   - ❌ Failure: Higher loss than control

3. **Layer 0 Utilization**:
   - ✅ Success: All 256 neurons consistently active (>90% usage)
   - ⚠️ Partial: 200-256 neurons active
   - ❌ Failure: <200 neurons active (bottleneck too large)

4. **Primitive Stability**:
   - ✅ Success: Layer 0 activation patterns converge and stabilize
   - Measured by: Cosine similarity of xy_sparse across batches
   - Target: >0.8 similarity for same input type

5. **Compositional Learning**:
   - ✅ Success: Higher layers show greater diversity than Layer 0
   - Measured by: Activation entropy per layer
   - Target: H(L1) > H(L0), H(L2) > H(L1), etc.

### Comparative Analysis (vs BDH_Paper_500M)

**Direct Comparisons**:
- Loss curves at iterations 10k, 25k, 50k, 100k
- Layer 0 active neuron count over time
- Final loss on held-out test set
- Layer-wise activation patterns

**Qualitative Analysis**:
- Does inference produce more coherent text?
- Do Layer 0 neurons show clearer specialization?
- Does the model generalize better to unseen domains?

---

## Implementation Plan

### Phase 1: Setup (Before Any Code) ✅

- [x] Create experiment directory structure
- [x] Write comprehensive README
- [ ] User review and approval
- [ ] Resolve any design ambiguities

### Phase 2: Code Implementation (After Approval)

1. **Create top-k constraint function** (`code/topk_constraint.py`):
   ```python
   def apply_topk_constraint(x_sparse, k=256):
       """Keep only top-k activations, zero out rest"""
   ```

2. **Modify BDH model** (`code/bdh_topk.py`):
   - Copy from `../../bdh.py`
   - Add top-k constraint to Layer 0 forward pass
   - Document modification clearly

3. **Training script** (`code/train.py`):
   - Copy from `../BDH_Paper_500M/code/train.py`
   - Import `bdh_topk` instead of base `bdh`
   - Add Layer 0 constraint metrics logging
   - Identical hyperparameters otherwise

4. **Dataset setup** (`data/`):
   - Symlink to `../BDH_Paper_500M/data/`
   - Reuse identical curriculum files

### Phase 3: Monitoring and Analysis

**Real-time Metrics** (logged to `metrics.jsonl`):
- Standard: iteration, loss, learning_rate, gpu_util
- Layer 0 specific:
  - `layer_0_active_neurons`: Count of non-zero activations
  - `layer_0_utilization`: Percentage of 256 used
  - `layer_0_top256_threshold`: Minimum activation value in top-256
  - `layer_0_sparsity`: Fraction of neurons zeroed by top-k

**Dashboard Integration**:
- Unified dashboard auto-discovers this experiment
- Layer 0 constraint metrics displayed
- Side-by-side comparison with control

**Analysis Scripts** (future):
- Compare convergence rates
- Analyze primitive stability
- Visualize Layer 0 neuron specialization

---

## Technical Details

### Top-K Constraint Implementation

**Approach 1: Per-head top-k** (Recommended):
```python
def apply_topk_constraint(x_sparse, k=256):
    """
    Apply top-k constraint per attention head.

    Args:
        x_sparse: (B, nh, T, N) - Layer 0 activations
        k: Number of top activations to keep

    Returns:
        x_sparse: (B, nh, T, N) - Top-k constrained
    """
    B, nh, T, N = x_sparse.shape

    # Get top-k indices per head
    k_per_head = k // nh  # 256 / 16 = 16 per head

    # For each head, keep only top-k activations
    topk_values, topk_indices = torch.topk(x_sparse, k=k_per_head, dim=-1)

    # Create mask and apply
    mask = torch.zeros_like(x_sparse)
    mask.scatter_(-1, topk_indices, 1.0)

    return x_sparse * mask
```

**Approach 2: Global top-k across all heads**:
```python
def apply_topk_constraint_global(x_sparse, k=256):
    """
    Apply global top-k across all neurons and heads.

    More restrictive - forces competition across heads.
    """
    B, nh, T, N = x_sparse.shape

    # Flatten across heads and neurons
    flat = x_sparse.view(B, T, -1)  # (B, T, nh*N)

    # Get global top-k
    topk_values, topk_indices = torch.topk(flat, k=k, dim=-1)

    # Create mask and reshape
    mask = torch.zeros_like(flat)
    mask.scatter_(-1, topk_indices, 1.0)
    mask = mask.view(B, nh, T, N)

    return x_sparse * mask
```

**Choice**: Start with Approach 1 (per-head) for balanced constraint

### Expected Behavior

**Early Training** (0-10k iters):
- Layer 0 will explore full activation space
- Top-k will select most useful 256 neurons
- High variance in which neurons are selected

**Mid Training** (10k-50k iters):
- Layer 0 neurons begin specializing
- Top-k selections become more consistent
- Primitive vocabulary emerges

**Late Training** (50k-100k iters):
- Layer 0 activations stabilize
- Consistent 256-neuron primitive set
- Higher layers build compositionally

---

## Hardware Configuration

**Parallel Training Setup**:
- Control (BDH_Paper_500M): GPU 0 (cuda:0)
- This experiment: GPU 1 (cuda:1)
- Both run simultaneously for real-time comparison

**Dashboard**:
- Port 8080: Unified dashboard showing both experiments
- Real-time loss curve comparison
- Layer 0 constraint metrics visualization

**Checkpoints**:
- Frequency: Every 1000 iterations
- Location: `runs/{timestamp}/checkpoints/`
- Size: ~5.6GB per checkpoint (403M params)

---

## Related Experiments

**Control Experiment**:
- `BDH_Paper_500M`: Same architecture, NO Layer 0 constraint
- Currently running on GPU 0
- Direct comparison target

**Future Variations**:
- `BDH_Paper_128-L0`: Tighter bottleneck (k=128)
- `BDH_Paper_512-L0`: Looser bottleneck (k=512)
- `BDH_Paper_256-AllLayers`: Top-k on ALL layers

**Inspiration**:
- Original BDH paper: Observed Layer 0 naturally uses ~200-300 neurons
- This experiment: Force exactly 256 to test primitive hypothesis

---

## Expected Outcomes

### If Hypothesis Confirmed

**We expect to see**:
1. Faster loss convergence (10-20% speedup)
2. Lower final cross-entropy loss
3. Consistent 256-neuron activation on Layer 0
4. Clearer layer specialization patterns
5. Better generalization to unseen text

**This would support**:
- The "brainstem bottleneck" theory
- Compositional learning through primitive reuse
- Layer 0 as a primitive vocabulary

### If Hypothesis Rejected

**Alternative outcomes**:
1. Slower convergence (bottleneck too restrictive)
2. Higher final loss (information bottleneck)
3. Underutilization of 256 neurons (too many)
4. Degraded higher-layer learning

**This would suggest**:
- Optimal bottleneck size differs from 256
- Layer 0 needs more flexibility
- Natural emergence superior to forced constraint

**Next steps if rejected**:
- Try different k values (128, 512)
- Try soft top-k (weighted instead of hard cutoff)
- Analyze which neurons were consistently zeroed

---

## Open Questions

1. **Optimal k value**: Is 256 the right bottleneck size?
   - May need experiments with k=128, 512 to find optimum

2. **Per-head vs global top-k**: Which constraint is better?
   - Start with per-head, can try global if needed

3. **Gradient flow**: Does top-k hurt gradient flow?
   - Monitor gradient magnitudes on Layer 0
   - May need straight-through estimator

4. **When to apply constraint**: Before or after Hebbian update?
   - Start with: after ReLU, before attention
   - Can experiment with different insertion points

5. **Curriculum interaction**: Does constraint interact with curriculum?
   - Does bottleneck help or hurt level transitions?
   - Monitor Layer 0 metrics across phase boundaries

---

## Success Metrics Dashboard

**Real-time Monitoring**:

| Metric | Target | Current | Status |
|--------|--------|---------|--------|
| Loss vs Control | -5% or better | — | 🔵 Pending |
| Layer 0 Active | 256 ±10 | — | 🔵 Pending |
| Convergence Speed | 20% faster | — | 🔵 Pending |
| Primitive Stability | >0.8 similarity | — | 🔵 Pending |
| Utilization | >90% of 256 | — | 🔵 Pending |

**Checkpoints for Analysis**:
- iter 10k: Early primitive formation
- iter 25k: Phase 1 → Phase 2 transition
- iter 50k: Mid-training stability
- iter 100k: Final primitive vocabulary

---

## Notes and Observations

**Design Rationale**:
- 256 neurons matches byte vocabulary size (symbolic parallel)
- Matches BDH paper's observed natural Layer 0 usage
- Small enough to force compression, large enough for expressiveness

**Key Difference from Control**:
- **Only** difference is Layer 0 top-k constraint
- Everything else identical (fair comparison)
- Can attribute performance differences to constraint

**Why This Matters**:
- Tests fundamental hypothesis about primitive learning
- Could inform future architectures (engineered bottlenecks)
- Validates or challenges "brainstem" analogy

---

## Implementation Checklist

- [x] Experiment directory created
- [x] README written with full design
- [ ] User approval received
- [ ] Top-k constraint function implemented
- [ ] Modified BDH model created
- [ ] Training script adapted
- [ ] Dataset symlinked
- [ ] Launch script created
- [ ] Dashboard integration verified
- [ ] Training started

---

**Experiment Lead**: Claude Code
**Review Status**: Awaiting user approval
**Next Step**: User review → Code implementation
