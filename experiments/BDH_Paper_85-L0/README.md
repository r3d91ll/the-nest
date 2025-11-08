# BDH_Paper_85-L0 - Constrained Layer 0 with 85 Core English Primitives

**Date**: 2025-11-08
**Experiment ID**: BDH_Paper_85-L0
**Status**: Setup Phase
**Role**: Treatment group (Layer 0 top-k=85 constraint)

---

## Experiment Overview

**Purpose**: Test if 85-primitive bottleneck with tight curriculum achieves 95-100% Layer 0 utilization and superior performance.

**Comparison**: Treatment for BDH_Paper_85-Control (unconstrained)

**Key Innovation**:
- **Optimal primitives**: 85 core English (matches curriculum content exactly)
- **Massive repetition**: 322K primitive exposures in 20K iterations
- **Tight bottleneck**: top-k=85 (vs previous 189)

---

## Hypothesis

**Primary Hypothesis**:
Constraining Layer 0 to exactly 85 active neurons (matching the 85 core English primitives) will result in:
1. **95-100% utilization** (vs 43.6% with 189 primitives)
2. **Faster convergence** (tighter bottleneck + massive repetition)
3. **Lower final loss** (better primitive reuse)
4. **Higher accuracy** (stable primitive foundation)

**Null Hypothesis**:
The primitive count (85 vs 189) makes no difference - utilization will remain ~45% and performance similar.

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
max_iters = 20000  # Tight curriculum = shorter training
device = "cuda:1"
```

### Curriculum

**Primitives**: 85 core English ASCII (32-126, excluding programming symbols)
```
 !"'()*+,-./0123456789:;<=>?ABCDEFGHIJKLMNOPQRSTUVWXYZ[]_abcdefghijklmnopqrstuvwxyz{}
```

**Why 85** (not 189)?
- **English-only curriculum**: No Spanish/French/German (no extended Latin needed)
- **No programming symbols**: Removed # $ % & @ \ ^ ` | ~ (not in curriculum)
- **Matches actual usage**: Previous experiment showed ~82 active neurons = validated 85 is optimal

**Structure** (20,000 iterations):
- **Phase 0** (0-1,000): Primitives × 100 + Syllables × 10 - **Layer 0 formation**
- **Phase 1** (1,000-3,000): Add 1,000 most common words - **Layer 1 emergence**
- **Phase 2** (3,000-5,000): Add 1,000 more words - **Layer 2 emergence**
- **Phase 3-5** (5,000-9,500): 3 cycles of (dictionary words + simple sentences) - **Layer 3-4 syntax**
- **Phase 6** (9,500-13,500): Paragraphs + definitions - **Layer 5+ coherence**
- **Phase 7** (13,500-20,000): Long-form text (Alice, simple math, stories) - **Full comprehension**

**Dataset Size**: ~475 MB (down from 1.4 GB)

**Primitive Repetition**: Model sees 85 primitives **322,000 times** in 20K iterations
- Phase 0: 100,000 exposures
- Phase 1: 100,000 exposures
- Phase 2-7: 122,000 exposures
- **Massive Hebbian reinforcement**

---

## What We Expect to See

### Expected Layer 0 Behavior (Constrained)

**Iteration Milestones**:
- **Iteration 100**: Primitives emerging (~50/85 active)
- **Iteration 500**: Primitives stabilizing (~75/85 active)
- **Iteration 1,000**: **100% utilization (85/85 active)**
- **Iteration 5,000**: Stable, all primitives consistently used
- **Iteration 20,000**: Stable, optimal primitive specialization

### Expected Performance

**Prediction**: Superior to unconstrained control
- **Loss**: Lower than control (tighter bottleneck = better reuse)
- **Accuracy**: Higher than control (stable primitive foundation)
- **Convergence**: Faster (forced specialization from iteration 1)

### Expected vs Previous Experiment (BDH_Paper_256-L0)

| Metric | Previous (189-prim) | Expected (85-prim) | Improvement |
|--------|---------------------|-------------------|-------------|
| L0 utilization | 43.6% (82/189) | 95-100% (80-85/85) | +55% |
| Loss (final) | 0.17 | <0.15 | Lower |
| Accuracy (final) | 98% | >98% | Maintained/Better |
| Dead neurons | 107 | 0-5 | Eliminated |

---

## Success Criteria

### Primary Success (Hypothesis Confirmed)

1. ✅ **Layer 0 utilization**: >90% by iteration 1,000 (vs 43.6% previous)
2. ✅ **Loss**: Lower than control at 20,000 iterations
3. ✅ **Convergence**: Reaches target loss faster than control
4. ✅ **Accuracy**: Maintains or exceeds 98%

### Partial Success

- ⚠️ Layer 0 utilization: 75-90% (better than 43.6%, but not optimal)
- ⚠️ Loss: Within ±5% of control
- ⚠️ Some dead neurons (5-10 unused)

### Failure (Hypothesis Rejected)

- ❌ Layer 0 utilization: <75% (no improvement over 189-prim)
- ❌ Loss: Higher than control
- ❌ Many dead neurons (>10 unused)

---

## Comparison to Previous Treatment (BDH_Paper_256-L0)

| Aspect | Previous Treatment | This Treatment | Change |
|--------|-------------------|---------------|--------|
| Primitives | 189 (visual + extended Latin) | 85 (English core) | -104 (-55%) |
| L0 constraint | top-k=189 | top-k=85 | Tighter |
| L0 utilization | 43.6% (82/189) | Expected: 95% | +51% |
| Dead neurons | 107 | Expected: 0-5 | -102 |
| Curriculum | 1.4 GB, 1.75% seen | 475 MB, massive repetition | Tighter |
| Primitive repetitions | ~20K | ~322K | +1,510% |
| Training iterations | 100K (interrupted at 46K) | 20K | Shorter |
| Final loss | 0.17 | Expected: <0.15 | Lower |

---

## Key Innovation: Hebbian Reinforcement Through Repetition

**Previous approach** (189-prim, 1.4 GB dataset):
- Model saw primitives ~20,000 times in 45K iterations
- Single-pass training (only 1.75% of dataset seen)
- Weak synaptic bonds (insufficient repetition)

**This approach** (85-prim, 475 MB tight curriculum):
- Model sees primitives **322,000 times** in 20K iterations
- Massive internal repetition (primitives in every iteration)
- Strong synaptic bonds (Hebbian learning thrives on repetition)
- **16× more repetition** in half the training time

---

## Top-K Constraint Mechanism

**Applied**: Layer 0 only (layers 1-15 unconstrained)

**Implementation**:
```python
if level == 0 and hasattr(C, 'layer0_topk'):
    x_sparse = apply_topk_constraint(x_sparse, k=85)
```

**Effect**:
- Keeps only top 85 highest activations per batch
- Zeros out remaining neurons
- Forces model to specialize on 85 core primitives
- Gradients flow to all neurons (straight-through estimator)

---

## Files

```
BDH_Paper_85-L0/
├── README.md                   # This file
├── EXPERIMENT_NOTES.md         # Implementation log
├── code/
│   ├── train.py                # Training script (top-k=85)
│   ├── dataset.py              # Multi-phase dataset loader
│   ├── bdh_topk.py             # BDH with top-k constraint
│   └── topk_constraint.py      # Top-k function
├── data_85primitives_tight/    # Shared curriculum (symlink)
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

## Launch Command

```bash
cd /home/todd/olympus/models/BDH/experiments/BDH_Paper_85-L0/code
source ../../../venv/bin/activate
python3 train.py --clean-start --device cuda:1 --max-iters 20000 --lr 0.0001
```

---

## Monitoring

### Key Metrics to Watch

**Iteration 1,000 Checkpoint**:
- Layer 0 active neurons (target: 80-85/85)
- Layer 0 utilization (target: >95%)
- Loss trend (should be decreasing steadily)

**Iteration 5,000 Checkpoint**:
- Compare to control loss
- Verify Layer 0 stability
- Check for dead neurons

**Iteration 10,000 Checkpoint**:
- Confirm superiority over control
- Analyze primitive specialization

**Iteration 20,000 Final**:
- Final loss vs control
- Final accuracy
- Layer 0 utilization
- Dead neuron count

### Dashboard

Launch unified dashboard:
```bash
cd /home/todd/olympus/models/BDH
python3 -m src.utils.dashboard.app --port 8080
```

Access at: http://localhost:8080

---

## References

- **Design Document**: `/home/todd/olympus/models/BDH/TIGHT_CURRICULUM_DESIGN.md`
- **Next Experiment Proposal**: `/home/todd/olympus/models/BDH/NEXT_EXPERIMENT_PROPOSAL.md`
- **85 Primitives**: `/home/todd/olympus/models/BDH/CORE_85_PRIMITIVES.txt`
- **Previous Treatment**: `/home/todd/olympus/models/BDH/experiments/BDH_Paper_256-L0/`
- **Analysis**: `/home/todd/olympus/models/BDH/experiments/45K_ITERATION_ANALYSIS.md`

---

**Status**: Setup in progress
**Next**: Build tight curriculum (Phase 0-7), copy training scripts, test launch
**Expected Duration**: ~8-10 hours (20K iterations @ ~0.5 sec/iter)
