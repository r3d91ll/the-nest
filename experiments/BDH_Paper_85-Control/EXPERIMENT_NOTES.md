# Experiment Notes: BDH_Paper_85-Control

**Date**: 2025-11-08
**Experiment ID**: BDH_Paper_85-Control
**Status**: Setup Phase
**Role**: Control (Unconstrained Layer 0)

---

## Hypothesis

**Research Question**: With 85 core English primitives and tight curriculum (massive repetition), does unconstrained Layer 0 show better specialization than previous baseline?

**Prediction**: ❌ NO - Even with optimal primitive set (85) and massive repetition (322K exposures), unconstrained Layer 0 will NOT specialize. Expected to use 1,000-5,000 neurons like BDH_Paper_500M (which used 9,024).

**Purpose**: Establish clean baseline for comparison with BDH_Paper_85-L0 (constrained)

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
max_iters = 20000
device = "cuda:0"
```

### Primitives (85 Core English)

```
 !"'()*+,-./0123456789:;<=>?ABCDEFGHIJKLMNOPQRSTUVWXYZ[]_abcdefghijklmnopqrstuvwxyz{}
```

**Why 85** (not 189)?
- Removed 94 extended Latin (¡¢£...ÿ) - never used in English curriculum
- Removed 10 programming symbols (# $ % & @ \ ^ ` | ~) - not in curriculum
- Previous experiment showed ~82 active neurons = validates 85 is optimal

---

## Curriculum Design

**Dataset Size**: ~475 MB (vs 1.4 GB previous)

**Primitive Repetition**: 322,000 exposures in 20,000 iterations (vs 20K in previous)

### Phase Structure (20,000 iterations total)

| Phase | Iterations | Content | Layer Target |
|-------|-----------|---------|--------------|
| 0 | 0-1,000 | Primitives × 100 + Syllables × 10 | Layer 0/1 formation |
| 1 | 1,000-3,000 | Add 1,000 most common words | Layer 2 emergence |
| 2 | 3,000-5,000 | Add 1,000 more words | Vocabulary expansion |
| 3-5 | 5,000-9,500 | 3 cycles: dictionary words + simple sentences | Layer 3-4 syntax |
| 6 | 9,500-13,500 | Paragraphs + definitions | Layer 5+ coherence |
| 7 | 13,500-20,000 | Long-form literature, philosophy, essays | Full comprehension |

**NOTE**: This curriculum intentionally **excludes mathematics** to isolate primitive formation from mathematical reasoning complexity. This creates a cleaner baseline focused solely on:
- Character/primitive specialization
- Natural language understanding
- Progressive linguistic complexity

Math will be added in future experiments once primitive specialization is validated.

---

## Expected Results

### Layer 0 Behavior (Unconstrained)

**Prediction**:
- Active neurons: **1,000-5,000** (diffuse, no specialization)
- Similar to BDH_Paper_500M: 9,024 neurons
- NO clear primitive bottleneck

### Performance

**Prediction**:
- Loss: **Higher** than BDH_Paper_85-L0 (constrained)
- Accuracy: **Lower** than BDH_Paper_85-L0
- Convergence: **Slower**

---

## Comparison to Previous Control (BDH_Paper_500M)

| Metric | Previous Control | This Control | Difference |
|--------|------------------|--------------|------------|
| Primitives | 189 | 85 | -104 (-55%) |
| Curriculum size | 1.4 GB | 475 MB | -66% |
| Primitive repetitions | ~20K | ~322K | +1,510% |
| Training iterations | 100K (stopped at 45K) | 20K | Shorter |
| Dataset seen | 1.75% | More, with massive repetition | Tighter |
| Final loss | 0.42 | TBD | - |
| Final accuracy | 74.6% | TBD | - |
| Layer 0 neurons | 9,024 | Expected: 1K-5K | More constrained |

---

## Success Criteria

### For Control Experiment

**Success** = Establishes clean baseline:
- ✅ Completes 20,000 iterations
- ✅ Logs all metrics correctly
- ✅ Provides comparison point for treatment

**Not Expected**:
- ❌ Layer 0 specialization (<500 neurons)
- ❌ Superior performance to treatment

---

## Implementation Log

### 2025-11-08 08:50 - Initial Setup

**Actions Taken**:
1. Created experiment directory
2. Created README.md with full design
3. Created EXPERIMENT_NOTES.md (this file)
4. Created directory structure (code/, data_85primitives_tight/, runs/)

**Status**: Awaiting curriculum build

**Next Steps**:
1. Build Phase 0-7 curriculum data
2. Copy training script from BDH_Paper_500M
3. Ensure NO top-k constraint in model
4. Test launch with first 100 iterations
5. Launch full 20K iteration run

---

## Files

```
BDH_Paper_85-Control/
├── README.md                   # Experiment design
├── EXPERIMENT_NOTES.md         # This file - implementation log
├── code/
│   ├── train.py                # Training script (to be copied)
│   ├── dataset.py              # Multi-phase loader (to be copied)
│   └── bdh.py                  # Standard BDH (unconstrained)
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
cd /home/todd/olympus/models/BDH/experiments/BDH_Paper_85-Control/code
source ../../../venv/bin/activate
python3 train.py --clean-start --device cuda:0 --max-iters 20000 --lr 0.0001
```

---

## RERUN AFTER BUG FIX - 2025-11-08 14:28

### Why Rerunning

**Bug Discovered in Treatment**: The Layer 0 top-k constraint in BDH_Paper_85-L0 was **per-head** (buggy) instead of **global** (correct).

**Impact on Control**: While Control has NO constraint, we must rerun for fair comparison with the FIXED treatment experiment.

### Previous Runs INVALIDATED

Previous runs compared against BUGGY treatment (per-head constraint):
- ❌ `runs/20251108_104541` - Invalid comparison (vs buggy treatment, stopped at 17,680 iters)
- ❌ `runs/20251108_121235` - Invalid comparison (vs buggy treatment, stopped at 17,680 iters)

**Archived for reference but not valid for comparison with fixed treatment.**

### Current Run (Clean Comparison)

**Run ID**: `20251108_142817`
**Status**: Running as baseline for FIXED treatment experiment
**Comparison**: BDH_Paper_85-L0 with FIXED global top-k constraint

**Expected**:
- Treatment (L0) shows 1:1 primitive-to-neuron mapping
- Control (this) shows distributed representations
- Control converges faster initially (no constraint)
- Treatment achieves cleaner primitive specialization

**GPU**: cuda:1 (RTX A6000)
**Screen**: `train_85-Control`
**Launch**: 2025-11-08 14:28 UTC

---

**Last Updated**: 2025-11-08 14:28
**Status**: RUNNING (baseline for fixed treatment, GPU 1, screen session active)
