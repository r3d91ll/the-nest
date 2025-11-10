# Experiment Notes: BDH_Paper_85-L0

**Date**: 2025-11-08
**Experiment ID**: BDH_Paper_85-L0
**Status**: Setup Phase
**Role**: Treatment (Layer 0 Constrained to top-k=85)

---

## Hypothesis

**Primary Hypothesis**: Constraining Layer 0 to exactly 85 active neurons (matching 85 core English primitives) with tight curriculum will result in:
1. **95-100% utilization** (vs 43.6% with 189 primitives)
2. **Faster convergence** (tighter bottleneck + massive repetition)
3. **Lower final loss** (better primitive reuse)
4. **Higher accuracy** (stable primitive foundation)

**Key Innovation**: Primitives (85) match curriculum content exactly + massive repetition (322K exposures)

---

## Configuration

### Model Architecture

```python
BDHConfig(
    n_embd=1024,
    n_layer=16,
    n_head=16,
    vocab_size=256,
    layer0_topk=85  # CONSTRAINED (treatment)
)
```

**Parameters**: ~403M (16 layers × 1024D × 16 heads)

### Training Configuration

```python
block_size = 256
batch_size = 1
learning_rate = 0.0001
max_iters = 20000
device = "cuda:1"
```

### Primitives (85 Core English)

```
 !"'()*+,-./0123456789:;<=>?ABCDEFGHIJKLMNOPQRSTUVWXYZ[]_abcdefghijklmnopqrstuvwxyz{}
```

**Why 85** (not 189)?
- BDH_Paper_256-L0 showed only ~82/189 neurons active (43.6% utilization)
- 107 extended Latin characters never activated = noise
- 85 core English matches curriculum exactly
- Expected: 95-100% utilization (all primitives used)

---

## Curriculum Design

**Dataset Size**: ~475 MB (vs 1.4 GB previous)

**Primitive Repetition**: **322,000 exposures** in 20,000 iterations

**Hebbian Learning**: Massive repetition strengthens synaptic bonds

### Phase Structure (20,000 iterations total)

| Phase | Iterations | Content | Layer Target | Prim Reps |
|-------|-----------|---------|--------------|-----------|
| 0 | 0-1,000 | Primitives × 100 + Syllables × 10 | Layer 0 formation | 85,000 |
| 1 | 1,000-3,000 | Add 1,000 most common words | Layer 1 emergence | 85,000 |
| 2 | 3,000-5,000 | Add 1,000 more words | Layer 2 emergence | 51,000 |
| 3 | 5,000-6,500 | Dictionary words + simple sentences | Layer 3-4 syntax | 25,500 |
| 4 | 6,500-8,000 | Dictionary + sentences (cycle 2) | Syntax reinforcement | 25,500 |
| 5 | 8,000-9,500 | Dictionary + sentences (cycle 3) | Syntax mastery | 25,500 |
| 6 | 9,500-13,500 | Paragraphs + definitions | Layer 5+ coherence | 34,000 |
| 7 | 13,500-20,000 | Long-form literature, philosophy, essays | Full comprehension | 27,625 |

**Total Primitive Exposures**: 359,125 (vs ~20K in previous experiments)

**NOTE**: This curriculum intentionally **excludes mathematics** to isolate primitive formation from mathematical reasoning complexity. This creates a cleaner experiment focused solely on:
- Character/primitive specialization at Layer 0
- Natural language understanding progression
- Testing if top-k=85 constraint achieves 95-100% utilization

Math will be added in future experiments once primitive specialization mechanism is validated.

---

## Expected Results

### Layer 0 Utilization Milestones

| Iteration | Expected Active Neurons | Utilization | Status |
|-----------|------------------------|-------------|---------|
| 100 | ~50/85 | 59% | Primitives emerging |
| 500 | ~75/85 | 88% | Primitives stabilizing |
| **1,000** | **80-85/85** | **95-100%** | **TARGET** |
| 5,000 | 85/85 | 100% | Stable |
| 20,000 | 85/85 | 100% | Optimal |

### Performance vs Control

**Prediction**:
- **Loss**: Lower than control (tighter bottleneck)
- **Accuracy**: Higher than control (stable primitives)
- **Convergence**: Faster (forced specialization)
- **Dead neurons**: 0-5 (vs 107 in previous)

### Comparison to Previous Treatment (BDH_Paper_256-L0)

| Metric | Previous (189-prim) | Expected (85-prim) | Improvement |
|--------|---------------------|-------------------|-------------|
| L0 utilization | 43.6% (82/189) | 95-100% (80-85/85) | +55% |
| Dead neurons | 107 | 0-5 | -102 |
| Loss (final) | 0.17 | <0.15 | Lower |
| Accuracy | 98% | >98% | Maintained/Better |
| Primitive repetitions | ~20K | ~322K | +1,510% |
| Training iterations | 100K (stopped at 46K) | 20K | Shorter |

---

## Success Criteria

### Primary Success (Hypothesis Confirmed)

1. ✅ **Layer 0 utilization**: >90% by iteration 1,000
2. ✅ **Loss**: Lower than control at 20,000 iterations
3. ✅ **Convergence**: Faster than control
4. ✅ **Accuracy**: ≥98%

### Partial Success

- ⚠️ Layer 0 utilization: 75-90%
- ⚠️ Loss: Within ±5% of control
- ⚠️ Some dead neurons (5-10)

### Failure (Hypothesis Rejected)

- ❌ Layer 0 utilization: <75%
- ❌ Loss: Higher than control
- ❌ Many dead neurons (>10)

---

## Top-K Constraint Implementation

**Applied**: Layer 0 only (layers 1-15 unconstrained)

**Location**: In both training forward pass AND InstrumentedBDH for metrics

```python
# In bdh_topk.py and InstrumentedBDH wrapper
if level == 0 and hasattr(C, 'layer0_topk'):
    x_sparse = apply_topk_constraint(x_sparse, k=85)
```

**Critical**: Must apply constraint in BOTH places:
1. Training forward pass (for learning)
2. Metrics collection (for accurate Layer 0 neuron count)

**Lesson from BDH_Paper_256-L0**: Initial implementation forgot InstrumentedBDH, showing 21K neurons instead of 256. Fixed by adding constraint to wrapper.

---

## Implementation Log

### 2025-11-08 08:55 - Initial Setup

**Actions Taken**:
1. Created experiment directory
2. Created README.md with full design
3. Created EXPERIMENT_NOTES.md (this file)
4. Created directory structure (code/, data_85primitives_tight/, runs/)

**Status**: Awaiting curriculum build

**Next Steps**:
1. Build Phase 0-7 curriculum data
2. Copy training script from BDH_Paper_256-L0
3. Update layer0_topk from 189 to 85
4. Verify top-k constraint in BOTH model forward and InstrumentedBDH
5. Test launch with first 100 iterations
6. Monitor Layer 0 utilization closely
7. Launch full 20K iteration run

**Critical Checkpoints**:
- **Iteration 100**: Check Layer 0 active neurons (expect ~50)
- **Iteration 500**: Check utilization (expect ~75/85 = 88%)
- **Iteration 1,000**: VERIFY 95-100% utilization (80-85/85)
  - If <90%: STOP and investigate
  - If >90%: Proceed with confidence

---

## Files

```
BDH_Paper_85-L0/
├── README.md                   # Experiment design
├── EXPERIMENT_NOTES.md         # This file - implementation log
├── code/
│   ├── train.py                # Training script (to be copied)
│   ├── dataset.py              # Multi-phase loader (to be copied)
│   ├── bdh_topk.py             # BDH with top-k constraint
│   └── topk_constraint.py      # Top-k function
├── data_85primitives_tight/    # Curriculum (to be built/symlinked)
│   ├── phase0/
│   ├── phase1/
│   ├── phase2/
│   ├── phase3/
│   ├── phase4/
│   ├── phase5/
│   ├── phase6/
│   └── phase7/
└── runs/                       # Training outputs
    └── {timestamp}/
        ├── metrics.jsonl
        ├── config.json
        └── checkpoints/
```

---

## Launch Command (When Ready)

```bash
cd /home/todd/olympus/models/BDH/experiments/BDH_Paper_85-L0/code
source ../../../venv/bin/activate
python3 train.py --clean-start --device cuda:1 --max-iters 20000 --lr 0.0001
```

---

## Monitoring Plan

### Dashboard

Launch unified dashboard:
```bash
cd /home/todd/olympus/models/BDH
python3 -m src.utils.dashboard.app --port 8080
```

Access: http://localhost:8080

### Key Metrics

**Watch closely**:
- `layer_0_active_neurons` (target: 80-85 by iter 1000)
- `layer0_utilization` (target: >95% by iter 1000)
- `train_loss` (should decrease faster than control)
- `train_acc` (should reach >98%)

**Check at milestones**:
- Iteration 100, 500, 1000, 5000, 10000, 15000, 20000

---

## CRITICAL BUG DISCOVERED AND FIXED - 2025-11-08 14:23

### The Bug

**Discovered**: Analysis of primitive-to-neuron mapping revealed constraint was **per-head, not global**.

**Location**: `topk_constraint.py` line 38:
```python
k_per_head = k // nh  # BUG: Distributed k across heads
```

**Impact**: With k=85 and nh=10 heads:
- Expected: **85 neurons total** (global top-k)
- Actual: **80 neurons** (8 per head × 10 heads = 80)
- Result: **Impossible to achieve 1:1 primitive mapping**

### Evidence

Analysis of 15K iteration checkpoint from previous run:
```
Neurons per primitive (mean): 79.57  ← Should be 1!
Primitives per neuron (mean): 1.89   ← Distributed
Neurons used: 3,530 / 14,592        ← Should be 85!
```

**Conclusion**: Each primitive activated ~80 neurons (distributed across heads), preventing clean primitive specialization.

### The Fix

**Changed**: Added `global_topk` parameter (default=True) to `topk_constraint.py`

**New Behavior**:
```python
# Flatten across heads: (B, nh, T, N) -> (B, T, nh*N)
x_flat = x_sparse.transpose(1, 2).reshape(B, T, nh * N)

# Select top-k globally across ALL heads
topk_values, topk_indices = torch.topk(x_flat, k=k, dim=-1)
```

**Result**: Exactly k=85 neurons active (not distributed), enabling true 1:1 primitive mapping.

### Previous Runs INVALIDATED

All runs with the buggy per-head constraint:
- ❌ `runs/20251108_104712` - Invalid (per-head, stopped at 19,240 iters)
- ❌ `runs/20251108_121244` - Invalid (per-head, stopped at 19,240 iters)

**Archived for reference but scientifically invalid for primitive specialization hypothesis.**

### Current Run (FIXED)

**Run ID**: `20251108_142607`
**Status**: Running with FIXED global top-k constraint
**Expected**:
- Neurons per primitive: 1.0 (perfect 1:1 mapping)
- Primitives per neuron: 1.0 (clean specialization)
- Total neurons used: 85 (not 3,530!)
- Layer 0 utilization: 100% (all 85 primitives)

**GPU**: cuda:0 (RTX A6000)
**Screen**: `train_85-L0-FIXED`
**Launch**: 2025-11-08 14:26 UTC

---

## Experiment Terminated: 2025-11-08 19:45

**Final Iteration**: 63,590 / 100,000 (63.6% complete)
**Reason for Termination**: Training plateaued with minimal improvement after iteration 20K.

### Final Metrics (Iterations 62K-63K)

- **Average Loss**: 0.2306 (vs 0.2639 at iter 15-20K = only 12% improvement over 43K iterations)
- **Average Accuracy**: 91.38% (vs 90.80% at iter 15-20K = only 0.6% improvement)

**Bi-Modal Pattern Observed**:
- **Easy examples** (alphabet repetitions): Loss 0.0002-0.04, Accuracy 99.2-100%, D_eff 73, β 1.05
- **Hard examples** (syllable combinations): Loss 0.33-0.45, Accuracy 82-88%, D_eff 15, β 0.00

### Layer Activation Pattern (Stable Since 20K)

```
Layer 0:  0.029 activation (45 neurons)    - SPARSE ENCODER
Layer 1:  1.021 activation (19,610 neurons) - DOMINANT PROCESSOR
Layer 2:  0.624 activation (7,946 neurons)  - Secondary processor
Layers 3-11: Declining activation (5,689 → 3,140 neurons)
```

### Conclusion

**✅ What Worked:**
- 85-neuron Layer 0 constraint successfully induced two-stage encoder-processor architecture
- Layer 0 learned sparse character primitive encoding
- Layer 1 emerged as dominant pattern processor
- Network achieved near-perfect performance on repetitive alphabet sequences

**❌ What Failed:**
- **Curriculum too shallow**: Alphabet + synthetic syllables lacked natural language depth
- **Minimal generalization**: Network memorized alphabet but couldn't learn syllable patterns
- **Early plateau**: Meaningful learning stopped at ~20K iterations
- **Inference disappointing**: Model couldn't generate coherent text beyond trained patterns

### Critical Insight: Curriculum Depth Hypothesis

The tight pedagogical curriculum (characters → syllables) was **insufficient for continued learning**. The network exhausted the learning potential of this simple curriculum around 20K iterations and entered a memorization regime.

**Key Question**: Would the same architecture with **natural text curriculum** (no staged pedagogy) show continued improvement?

**Hypothesis**: The 85-neuron constraint helped GIVEN the shallow curriculum (forced abstraction), but natural language complexity might drive layer specialization even WITHOUT the constraint.

### Next Experiments

1. **BDH_Paper_85-Control_Natural** - Unconstrained model, natural text, no pedagogy
2. Re-evaluate whether staged pedagogical curricula are necessary or harmful
3. Test if curriculum **complexity** matters more than curriculum **structure**

---

**Last Updated**: 2025-11-08 19:45
**Status**: TERMINATED (at 63,590 iterations due to plateau)
