# BDH_Paper_85-Control - Unconstrained Baseline with 85 Core English Primitives

**Date**: 2025-11-08
**Experiment ID**: BDH_Paper_85-Control
**Status**: Setup Phase
**Role**: Control group (unconstrained Layer 0)

---

## Experiment Overview

**Purpose**: Establish baseline performance with 85 core English primitives and tight curriculum, WITHOUT Layer 0 constraint.

**Comparison**: Control for BDH_Paper_85-L0 (constrained)

**Key Difference from Previous Experiments**:
- **Primitives**: 85 core English (vs 189 visual primitives)
- **Curriculum**: Tight, repetitive (475 MB vs 1.4 GB)
- **Pedagogy**: Massive primitive repetition (322K exposures in 20K iterations)

---

## Hypothesis

**Research Question**: With tighter primitives (85 vs 189) and massive repetition, does unconstrained Layer 0 show better specialization?

**Null Hypothesis**: Even with optimal primitive set and repetition, unconstrained Layer 0 will NOT specialize (will use 1000+ neurons like previous control)

---

## Configuration

### Model Architecture

```python
BDHConfig(
    n_embd=1024,
    n_layer=16,
    n_head=16,
    vocab_size=256,
    layer0_topk=None  # UNCONSTRAINED (control)
)
```

**Parameters**: ~403M (16 layers × 1024D × 16 heads)

### Training Configuration

```python
block_size = 256
batch_size = 1
learning_rate = 0.0001
max_iters = 20000  # Tight curriculum = shorter training
device = "cuda:0"
```

### Curriculum

**Primitives**: 85 core English ASCII (32-126, excluding programming symbols)
```
 !"'()*+,-./0123456789:;<=>?ABCDEFGHIJKLMNOPQRSTUVWXYZ[]_abcdefghijklmnopqrstuvwxyz{}
```

**Removed** (10 programming symbols): `# $ % & @ \ ^ \` | ~`

**Structure** (20,000 iterations):
- **Phase 0** (0-1,000): Primitives × 100 + Syllables × 10
- **Phase 1** (1,000-3,000): Add 1,000 most common words
- **Phase 2** (3,000-5,000): Add 1,000 more words
- **Phase 3-5** (5,000-9,500): 3 cycles of (dictionary words + simple sentences)
- **Phase 6** (9,500-13,500): Paragraphs + definitions
- **Phase 7** (13,500-20,000): Long-form text (Alice, simple math, stories)

**Dataset Size**: ~475 MB (down from 1.4 GB)

**Primitive Repetition**: Model sees 85 primitives **322,000 times** in 20K iterations

---

## What We Expect to See

### Expected Layer 0 Behavior (Unconstrained)

**Prediction**: Layer 0 will use **1000-5000 neurons** (diffuse activation)
- Similar to BDH_Paper_500M (9,024 neurons)
- No specialization despite tight curriculum
- Information spread across many neurons

### Expected Performance

**Prediction**: Lower performance than constrained experiment
- Loss: Higher than BDH_Paper_85-L0
- Accuracy: Lower than BDH_Paper_85-L0
- Convergence: Slower

---

## Success Criteria

### For This Experiment (Control)

**Success** = Establishes clean baseline:
- ✅ Runs to completion (20,000 iterations)
- ✅ Logs all metrics correctly
- ✅ Provides comparison point for treatment

**Not Expected**:
- ❌ Layer 0 specialization
- ❌ Better performance than treatment

---

## Comparison to Previous Control (BDH_Paper_500M)

| Aspect | Previous Control | This Control | Change |
|--------|------------------|--------------|--------|
| Primitives | 189 (visual) | 85 (English core) | -104 (-55%) |
| Curriculum | 1.4 GB, 1.75% seen | 475 MB, massive repetition | Tighter |
| Primitive repetitions | ~20K | ~322K | +1,510% |
| Training iterations | 100K (interrupted at 45K) | 20K | Shorter |
| Expected L0 neurons | 9,024 (observed) | 1,000-5,000 | More constrained |

---

## Files

```
BDH_Paper_85-Control/
├── README.md                   # This file
├── EXPERIMENT_NOTES.md         # Implementation log
├── code/
│   ├── train.py                # Training script (no top-k)
│   ├── dataset.py              # Multi-phase dataset loader
│   └── bdh.py                  # Standard BDH model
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
cd /home/todd/olympus/models/BDH/experiments/BDH_Paper_85-Control/code
source ../../../venv/bin/activate
python3 train.py --clean-start --device cuda:0 --max-iters 20000 --lr 0.0001
```

---

## References

- **Design Document**: `/home/todd/olympus/models/BDH/TIGHT_CURRICULUM_DESIGN.md`
- **85 Primitives**: `/home/todd/olympus/models/BDH/CORE_85_PRIMITIVES.txt`
- **Previous Control**: `/home/todd/olympus/models/BDH/experiments/BDH_Paper_500M/`
- **Analysis**: `/home/todd/olympus/models/BDH/experiments/45K_ITERATION_ANALYSIS.md`

---

**Status**: Setup in progress
**Next**: Build curriculum, copy training scripts, test launch
