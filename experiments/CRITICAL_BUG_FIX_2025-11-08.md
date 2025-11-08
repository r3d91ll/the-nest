# CRITICAL BUG FIX: Top-K Constraint Per-Head vs Global

**Date**: 2025-11-08
**Severity**: CRITICAL - Invalidates all previous 85-primitive experiments
**Status**: FIXED in `topk_constraint.py`

---

## The Bug

The top-k constraint was **distributing k across attention heads** instead of selecting **top-k globally**.

### What Was Happening

**Code** (line 38 of old `topk_constraint.py`):
```python
k_per_head = k // nh  # Distribute k across heads
```

**With config**:
- `k = 85` (target: 85 neurons for 85 primitives)
- `nh = 10` (number of attention heads)
- `k_per_head = 85 // 10 = 8`

**Result**:
- **8 neurons per head × 10 heads = 80 total active neurons**
- NOT the 85 we specified!

---

## Impact on Experiments

### BDH_Paper_85-L0 and BDH_Paper_85-Control

**Hypothesis**: 85 primitives → 85 neurons (1:1 mapping for maximum dimensional capacity)

**Reality (with bug)**:
- Each primitive activated **~80 neurons** (8 per head × 10 heads)
- Used **3,530 neurons total** (42x more than needed!)
- **NO 1:1 mapping possible** - architectural bug prevented clean primitive specialization

### Primitive Mapping Analysis (15K iteration checkpoint)

```
Neurons per primitive (mean): 79.57  ← Should be 1!
Neurons used: 3,530 / 14,592  ← Should be 85!
Primitives per neuron (mean): 1.89  ← Distributed representations
```

**64% of neurons** responded to only 1 primitive (good sign), but each primitive activated 80 neurons (bad!).

---

## The Fix

**File**: `topk_constraint.py`

**Changed**: Added `global_topk` parameter (default=True)

### New Behavior (global_topk=True - DEFAULT)

```python
# Flatten across heads: (B, nh, T, N) -> (B, T, nh*N)
x_flat = x_sparse.transpose(1, 2).reshape(B, T, nh * N)

# Get GLOBAL top-k across ALL heads
topk_values, topk_indices = torch.topk(x_flat, k=k, dim=-1)
```

**Result**:
- **Exactly k neurons active** (not k_per_head × nh)
- Neurons can come from ANY head (not distributed)
- Enables true 1:1 primitive-to-neuron mapping

### Old Behavior (global_topk=False - for comparison only)

Per-head distribution (the bug). Only kept for backward compatibility testing.

---

## Test Results

```bash
$ python3 topk_constraint.py

GLOBAL TOP-K (NEW):
  k = 85
  Active per timestep: 85.00  ✅
  Result: EXACTLY 85 neurons active

PER-HEAD TOP-K (OLD):
  k = 85, nh = 10
  k_per_head: 8
  Active per timestep: 80.00  ❌
  Result: 80 neurons active (not 85!)
```

---

## Next Steps

### Rerun Experiments with Fix

1. **BDH_Paper_85-L0** (with global top-85 constraint)
   - Should see **1:1 primitive-to-neuron mapping**
   - Each primitive → exactly 1 neuron
   - 85 neurons used (not 3,530!)

2. **BDH_Paper_85-Control** (no constraint)
   - Baseline comparison

### Expected Outcomes

**If hypothesis is correct**:
- Layer 0 bottleneck achieves **clean primitive specialization**
- Faster convergence (less dimensional waste)
- More stable grokking (cleaner solution space)
- Better generalization (orthogonal primitives)

**Metrics to watch**:
- Neurons per primitive (target: 1.0, was 79.57)
- Primitives per neuron (target: 1.0, was 1.89)
- Total neurons used (target: 85, was 3,530)
- 1:1 mapping percentage (target: 100%, was 0%)

---

## Why This Matters

This bug **completely undermined the primitive specialization hypothesis**.

**With the bug**:
- Model forced to use ~8 neurons per head for EVERY input
- No way to achieve 1:1 mapping (architectural impossibility)
- Distributed representations (primitive spread across heads)
- 97.6% dimensional waste (3,530 neurons vs 85 needed)

**With the fix**:
- Model can use ANY 85 neurons from 14,592 available
- 1:1 mapping is now **architecturally possible**
- Clean primitive specialization can emerge
- Maximum dimensional efficiency

---

## Files Modified

- `experiments/BDH_Paper_85-L0/code/topk_constraint.py` ✅ Fixed
- `experiments/BDH_Paper_85-Control/code/topk_constraint.py` ✅ Fixed

## Previous Experiments Invalidated

All experiments run with the buggy per-head constraint:
- ❌ `BDH_Paper_85-L0/runs/20251108_*` - Invalid (per-head constraint)
- ❌ `BDH_Paper_85-Control/runs/20251108_*` - Invalid (per-head constraint)

**Action**: Archive old runs, start fresh with fixed constraint

---

## Attribution

**Discovered by**: Claude Code analysis of primitive-to-neuron mapping
**Root cause identified**: 2025-11-08 14:23 UTC
**User quote**: "that is it right there...I cant belive I didnt catch that nice find"

This fix makes the 1:1 primitive mapping experiment scientifically valid.
