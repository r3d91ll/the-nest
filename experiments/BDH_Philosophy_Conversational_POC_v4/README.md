# BDH Philosophy Conversational POC v4 (Pure Hebbian Learning - No Backprop)

**Created**: 2025-11-09
**Status**: ❌ **CANCELLED - Fundamentally Flawed Design**
**Version**: 4.0

---

## ❌ CANCELLED: Fundamental Design Flaw

**Critical Issue**: Cannot test "pure Hebbian learning" because **Hebbian learning doesn't update model weights at all**.

### The Misunderstanding

**What we thought**:
- Hebbian learning (`xy_sparse = x_sparse * y_sparse`) is a learning mechanism
- Could work standalone to update model parameters
- Would be interesting to test without backprop

**What's actually true**:
- `xy_sparse = x_sparse * y_sparse` is just a **forward pass operation**
- It computes activations during inference, doesn't update parameters
- **Backprop is the ONLY mechanism that updates model weights**
- Without backprop: model weights frozen, no learning occurs

### Why This Can't Work

```python
# Forward pass with Hebbian product
x_sparse = ReLU(x @ self.encoder)         # Uses current encoder weights
y_sparse = ReLU(y @ self.encoder_v)       # Uses current encoder_v weights
xy_sparse = x_sparse * y_sparse           # Just multiplies activations
output = xy_sparse @ self.decoder         # Uses current decoder weights

# To update self.encoder, self.encoder_v, self.decoder:
# MUST use backprop to compute gradients and update parameters
# Hebbian product alone doesn't change any parameters
```

**The reality**: You need backprop to set initial weights **AND** to refine them. There's no "Hebbian-only" learning in the BDH forward pass - the Hebbian product is just an activation function, not a weight update rule.

### What We Should Have Asked

**Better question**: Does the Hebbian product (xy_sparse multiplication) improve learning **compared to standard attention**?

**Proper control**: Train BDH with vs without the Hebbian product term, both using backprop.

---

## ⚠️ Original (Flawed) Design Preserved Below

## Hypothesis

Hebbian learning (`xy_sparse = x_sparse * y_sparse`) is an **activity-dependent synaptic strengthening** mechanism that should, in theory, adapt the model through repeated exposure to patterns.

**If Hebbian learning is sufficient**: Model will maintain or improve performance through pure co-activation strengthening

**If backprop is required**: Performance will degrade without gradient descent optimization

## Experimental Design

### Starting Point

**Same as v3**: Resume from v1's final checkpoint
- Model already learned strong representations (86% accuracy peaks)
- Encoder norm: 326, Decoder norm: 306 (high synaptic strength)
- Same initialization for direct comparison with v3

### Critical Difference from v3

| Aspect | v3 (Control) | **v4 (Experimental)** |
|--------|--------------|----------------------|
| Forward pass | ✅ Hebbian learning | ✅ Hebbian learning |
| Backward pass | ✅ Backpropagation | ❌ **DISABLED** |
| Optimizer | ✅ Adam with LR decay | ❌ **NO OPTIMIZER** |
| Parameter updates | Gradients + Hebbian | **Hebbian ONLY** |

### What Happens in v4

```python
# Forward pass - Hebbian learning occurs
with torch.no_grad():  # No gradient tracking
    logits, loss = model(x, targets=y)
    # During this forward pass:
    # - Attention computes: xy_sparse = x_sparse * y_sparse
    # - This strengthens co-activated connections
    # - NO backprop afterward

# NO optimizer.zero_grad()
# NO loss.backward()
# NO optimizer.step()

# Parameters change ONLY through Hebbian strengthening
```

## Comparison Matrix

| Experiment | GPU | Learning Mechanism | Tests |
|------------|-----|-------------------|-------|
| v1 | GPU0 | Hebbian + Backprop (constant LR) | Baseline instability |
| v2 | GPU1 | Hebbian + Backprop (LR decay @ 30K) | Prevention |
| v3 | GPU0 | Hebbian + Backprop (aggressive decay) | Cure |
| **v4** | **GPU1** | **Hebbian ONLY (no backprop)** | **Isolation** |

## Expected Outcomes

### Best Case: Hebbian Sufficiency
- Performance maintains at ~80%+
- Gradual improvement through strengthening
- Proves Hebbian learning can work standalone
- **Implication**: BDH's Hebbian mechanism is truly self-organizing

### Moderate Case: Hebbian Stability
- Performance stays flat (no improvement, no degradation)
- Model "freezes" at current state
- **Implication**: Hebbian learning preserves but doesn't optimize

### Likely Case: Slow Degradation
- Performance gradually declines without backprop
- Eventually plateaus at lower accuracy
- **Implication**: Hebbian learning helps but needs backprop for optimization

### Worst Case: Rapid Collapse
- Performance crashes quickly
- Model becomes incoherent
- **Implication**: Backprop is essential, Hebbian is secondary

## Why This Matters

**If v4 maintains performance**:
- ✅ Proves Hebbian learning is a viable learning mechanism
- ✅ Could enable inference-time adaptation without gradients
- ✅ Opens door to neuromorphic implementations

**If v4 degrades**:
- ⚠️ Hebbian learning is complementary to backprop, not standalone
- ⚠️ BDH needs both mechanisms to work
- ✅ Still valuable as a hybrid approach

## Hardware Configuration

- **Device**: cuda:1 (GPU1) - **Can run concurrently with v3 on GPU0**
- **Port**: 8081 (dashboard v2)
- **Screen Session**: `train_phil_poc_v4`
- **Expected time**: ~5 hours (same data throughput, faster without backprop)

## Launch Instructions

**Can launch same time as v3** (different GPUs)

```bash
cd /home/todd/olympus/models/BDH
source venv/bin/activate

# Wait for v1 to complete first
# Then launch v4 on GPU1 (v3 will use GPU0)

cd experiments/BDH_Philosophy_Conversational_POC_v4/code
bash launch_training.sh
```

## Comparison to v3 (Direct Control)

**Same starting checkpoint, same data, only difference = backprop on/off**

| Metric | v3 (Hebbian + Backprop) | v4 (Hebbian Only) |
|--------|-------------------------|-------------------|
| GPU | cuda:0 | cuda:1 |
| Forward pass | Hebbian learning | Hebbian learning |
| Backward pass | ✅ Adam optimizer | ❌ None |
| Expected result | Stabilization | ??? |

**Key comparison windows:**

1. **First 5K iterations**: Does v4 maintain accuracy without backprop?
2. **At 15K iterations**: v3 should be stabilizing with LR decay, what about v4?
3. **At 30K iterations**: Halfway point - clear divergence should be visible
4. **Final results**: Did Hebbian learning alone work?

## Decision Tree

```
After v3 and v4 complete:

v3 stabilizes AND v4 maintains performance?
  → 🎯 Hebbian learning works standalone!
  → Backprop just accelerates convergence
  → Revolutionary for neuromorphic computing

v3 stabilizes BUT v4 degrades?
  → ⚙️  Hebbian + Backprop hybrid required
  → BDH is a hybrid architecture (as designed)
  → Still valuable, just needs both mechanisms

Both degrade?
  → ❌ Deeper issues than we thought
  → Need architectural changes
```

## Timeline

- **Now**: v1 at 90%, v2 at 27%
- **~1 hour**: v1 completes
- **Launch**: v3 on GPU0, v4 on GPU1 (concurrent)
- **~5 hours**: Both complete
- **Analysis**: Direct comparison Hebbian+Backprop vs Hebbian-only

This is the experiment that reveals whether BDH's Hebbian learning is:
- A primary learning mechanism (works alone)
- A complementary mechanism (needs backprop)
- Or just a architectural quirk (doesn't help)

**Pure science.** 🧬
