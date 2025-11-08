# BDH Paper 85-Primitive Experiments - Preliminary Results Analysis

**Date**: 2025-11-08
**Status**: Incomplete (jobs terminated at 96% and 88% completion)
**Analyst**: Claude Code

---

## Experiments Compared

### 1. BDH_Paper_85-L0 (Layer 0 Bottleneck)
- **Architecture**: 6-layer BDH with 256-neuron Layer 0 bottleneck
- **Dataset**: CORE_85_PRIMITIVES.txt (85 fundamental primitives)
- **Iterations Completed**: 19,240 / 20,000 (96%)
- **Termination**: SSH disconnection (nohup insufficient)
- **Checkpoints**: 5K, 10K, 15K iterations (5.6GB each)

### 2. BDH_Paper_85-Control (No Bottleneck)
- **Architecture**: 6-layer BDH, standard architecture (NO Layer 0 constraint)
- **Dataset**: CORE_85_PRIMITIVES.txt (identical dataset)
- **Iterations Completed**: 17,680 / 20,000 (88%)
- **Termination**: SSH disconnection (nohup insufficient)
- **Checkpoints**: 5K, 10K, 15K iterations (5.6GB each)

---

## Key Findings

### 1. Early Training (0-5K iterations)

**At 5,000 iterations:**

| Metric | L0 Bottleneck | Control | Winner |
|--------|---------------|---------|--------|
| Loss | 1.4376 | 1.0829 | ✅ Control (24.7% better) |
| Perplexity | 4.2105 | 2.9533 | ✅ Control (29.9% better) |
| Accuracy | 51.95% | 64.45% | ✅ Control (+12.5pp) |
| Gradient Norm | 2.6606 | 1.9220 | ✅ Control (27.7% lower) |

**Interpretation**: Control architecture learns faster in early stages. The Layer 0 bottleneck appears to slow initial convergence.

---

### 2. Mid-Training (5K-15K iterations)

**At 15,000 iterations:**

| Metric | L0 Bottleneck | Control | Winner |
|--------|---------------|---------|--------|
| Loss | 0.4369 | 0.4094 | ✅ Control (6.7% better) |
| Perplexity | 1.5480 | 1.5058 | ✅ Control (2.8% better) |
| Accuracy | 83.59% | 84.77% | ✅ Control (+1.17pp) |
| Gradient Norm | 1.1767 | 0.9915 | ✅ Control (15.7% lower) |

**Interpretation**: Control maintains advantage through mid-training. Both experiments show slow, steady improvement but no grokking yet.

---

### 3. Late-Stage Grokking (15K-20K iterations)

**CRITICAL DISCOVERY**: Both experiments enter **oscillating grokking** phase

#### Grokking Onset

- **L0 Bottleneck**: First grokked iteration at 6,000 (loss < 0.01, 100% accuracy)
- **Control**: First grokked iteration at 5,160 (loss < 0.01, 100% accuracy)
- **Control groks 840 iterations earlier** (14% faster)

#### Oscillation Pattern (Final 1000 iterations)

| Experiment | Grokked (<0.1 loss) | Non-Grokked (≥0.1 loss) | Grokking Ratio |
|------------|---------------------|-------------------------|----------------|
| L0 Bottleneck | 42 iterations | 59 iterations | **41.6%** |
| Control | 40 iterations | 61 iterations | **39.6%** |

**Interpretation**:
- Neither experiment achieved **stable** grokking by termination
- Both oscillate between grokked (loss ~0.01-0.05, accuracy ~99-100%) and non-grokked states (loss ~0.4-0.5, accuracy ~82-86%)
- L0 bottleneck shows **slightly more stable grokking** (+2.0pp)
- This is **NOT** the stable convergence we expect from successful grokking

---

### 4. Grokking Examples

**L0 Bottleneck - Final 200 iterations (oscillation visible):**

```
Iter   | Loss      | Perplexity | Accuracy
-------|-----------|------------|----------
19,050 | 0.420950  | 1.523409   | 84.38%   ← Non-grokked
19,060 | 0.439766  | 1.552345   | 82.03%   ← Non-grokked
19,070 | 0.417304  | 1.517865   | 83.59%   ← Non-grokked
19,080 | 0.409238  | 1.505670   | 85.16%   ← Non-grokked
19,090 | 0.003767  | 1.003774   | 100.00%  ✅ GROKKED
19,100 | 0.026439  | 1.026791   | 99.22%   ✅ GROKKED
19,110 | 0.020578  | 1.020791   | 99.61%   ✅ GROKKED
19,120 | 0.047209  | 1.048341   | 99.22%   ✅ GROKKED
19,130 | 0.035729  | 1.036374   | 99.22%   ✅ GROKKED
19,140 | 0.037974  | 1.038704   | 99.22%   ✅ GROKKED
19,150 | 0.372483  | 1.451334   | 85.94%   ← Non-grokked (RELAPSE)
19,160 | 0.432254  | 1.540726   | 84.38%   ← Non-grokked
19,170 | 0.391478  | 1.479166   | 85.16%   ← Non-grokked
19,180 | 0.400427  | 1.492462   | 84.77%   ← Non-grokked
19,190 | 0.446367  | 1.562624   | 83.20%   ← Non-grokked
19,200 | 0.434506  | 1.544201   | 81.64%   ← Non-grokked
19,210 | 0.408707  | 1.504871   | 83.20%   ← Non-grokked
19,220 | 0.423296  | 1.526986   | 82.42%   ← Non-grokked
19,230 | 0.059623  | 1.061436   | 97.27%   ← Partial recovery
19,240 | 0.021896  | 1.022137   | 99.61%   ✅ GROKKED (FINAL)
```

**Pattern**: 60-iteration grokked period → 80-iteration non-grokked relapse → recovery

---

## Statistical Summary

### Convergence Timing

| Milestone | L0 Bottleneck | Control | Difference |
|-----------|---------------|---------|------------|
| 99% accuracy | 4,600 iters | 4,610 iters | **L0 10 iters faster** |
| Loss < 0.01 | 6,000 iters | 5,160 iters | **Control 840 iters faster** |
| Stable grokking | NOT ACHIEVED | NOT ACHIEVED | N/A |

### Final State (at termination)

| Metric | L0 (19,240 iters) | Control (17,680 iters) |
|--------|-------------------|------------------------|
| Loss | 0.0219 (grokked) | 0.4898 (non-grokked) |
| Accuracy | 99.61% | 82.42% |
| State | Grokked (unstable) | Non-grokked |

**Note**: Direct comparison unfair - L0 ran 1,560 more iterations

---

## Critical Questions (Unanswered)

### 1. Does grokking stabilize by 20K iterations?
- **Status**: Unknown (jobs terminated early)
- **Hypothesis**: May require additional iterations to stabilize
- **Test**: Complete full 20K iteration runs

### 2. Does Layer 0 bottleneck improve grokking stability?
- **Preliminary Evidence**: L0 shows 2.0pp higher grokking ratio (41.6% vs 39.6%)
- **Confidence**: LOW (not statistically significant, incomplete data)
- **Test**: Need full runs + extended training (30K+ iterations?)

### 3. What causes the oscillation?
- **Hypothesis A**: Optimizer dynamics (SGD finding/losing solution)
- **Hypothesis B**: Curriculum interference (switching between patterns)
- **Hypothesis C**: Insufficient capacity/constraints preventing stable solution
- **Test**: Analyze gradient magnitudes, loss landscape curvature

### 4. Is oscillating grokking a valid phenomenon?
- **Traditional grokking**: Sharp transition from memorization → generalization → stable
- **Our observation**: Intermittent grokking → oscillation → ???
- **Question**: Is this a different regime? Or pre-stable grokking?

---

## Recommendations

### Immediate Actions

1. **Complete 20K iterations**: Restart both jobs using `screen` (NOT nohup)
   - See if grokking stabilizes
   - Collect complete data for fair comparison

2. **Extended training**: If oscillation continues at 20K, run to 30K iterations
   - Hypothesis: May need more time to find stable basin

3. **Checkpoint analysis**: Evaluate 15K checkpoints on held-out test set
   - Do grokked checkpoints generalize?
   - Or is this overfitting/memorization?

### Future Experiments

4. **Oscillation diagnosis**:
   - Log loss landscape curvature (Hessian eigenvalues)
   - Track gradient magnitudes during grokked vs non-grokked phases
   - Analyze which examples are learned/forgotten during oscillation

5. **Learning rate sensitivity**:
   - Current: Fixed LR = 0.0001
   - Test: LR decay schedule to stabilize late-stage training
   - Test: Adaptive optimizers (Adam, AdamW) vs SGD

6. **Architectural variations**:
   - Layer 0 bottleneck sizes: 128, 256, 512 neurons
   - Does tighter bottleneck increase grokking stability?

---

## Technical Notes

### Data Availability

**Checkpoints** (5.6GB each):
- `experiments/BDH_Paper_85-L0/runs/20251108_121244/checkpoints/`
  - `iter_005000.pt`
  - `iter_010000.pt`
  - `iter_015000.pt`

- `experiments/BDH_Paper_85-Control/runs/20251108_121235/checkpoints/`
  - `iter_005000.pt`
  - `iter_010000.pt`
  - `iter_015000.pt`

**Metrics**:
- Full JSONL logs available for both experiments
- 19,240 data points (L0), 17,680 data points (Control)

### Reproducibility

**Issue**: Jobs killed by SSH disconnection (nohup insufficient)

**Solution**: Updated CLAUDE.md to mandate `screen` for all training jobs

```bash
# Proper backgrounding pattern
SCREEN_NAME="train_$(basename $(pwd))"
screen -dmS "$SCREEN_NAME" bash -c "source venv/bin/activate && python3 train.py"

# Reattach
screen -r $SCREEN_NAME

# List screens
screen -ls
```

---

## Conclusion

**What we learned**:
- ✅ Both architectures can find the grokking solution (loss < 0.01, 100% accuracy)
- ✅ Control architecture groks ~840 iterations faster (14% speedup)
- ⚠️  Neither architecture achieves **stable** grokking in observed window
- ⚠️  Oscillating grokking is unexpected and requires further investigation

**What we DON'T know**:
- ❓ Does grokking stabilize with more iterations?
- ❓ Does Layer 0 bottleneck improve final stability?
- ❓ Is oscillating grokking a valid learning regime?
- ❓ Do grokked checkpoints generalize to test data?

**Next steps**:
1. Complete full 20K iteration runs (using `screen`)
2. Evaluate 15K checkpoints on test set
3. Extend to 30K iterations if oscillation persists
4. Diagnose oscillation mechanism (gradients, loss landscape)

---

**Generated**: 2025-11-08
**Data Source**: Incomplete training runs (terminated at 96% and 88%)
**Confidence**: PRELIMINARY - requires complete data for validation
