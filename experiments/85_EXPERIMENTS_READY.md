# 85-Primitive Experiments Ready to Launch ✅

**Date**: 2025-11-08
**Status**: Ready to launch

## Summary

Both experiments are configured, tested, and ready to launch with the 85-primitive tight curriculum.

## Experiments

### 1. BDH_Paper_85-Control (Baseline)

**Location**: `experiments/BDH_Paper_85-Control/`

**Configuration**:
- Architecture: 12 layers × 1140D × 10 heads = 499.6M params
- Layer 0 constraint: **NONE** (unconstrained baseline)
- Curriculum: 85-primitive tight (20K iterations, 8 phases)

**Hypothesis**: Without Layer 0 constraint, 85 primitives diffuse across 1,000-5,000 neurons

**Expected Results**:
- Layer 0 utilization: Low (~0.5-2% of neurons)
- Primitive representations: Diffuse, no specialization
- Performance: Baseline for comparison

**Launch**:
```bash
cd experiments/BDH_Paper_85-Control
./launch_training.sh
```

### 2. BDH_Paper_85-L0 (Treatment)

**Location**: `experiments/BDH_Paper_85-L0/`

**Configuration**:
- Architecture: 12 layers × 1140D × 10 heads = 499.6M params
- Layer 0 constraint: **top-k=85** (constrained to 85 primitives)
- Curriculum: 85-primitive tight (20K iterations, 8 phases)

**Hypothesis**: With top-k=85, Layer 0 achieves 95-100% utilization and forms clean primitive representations

**Expected Results**:
- Layer 0 utilization: 95-100% (80-85/85 active neurons)
- Primitive representations: Clean, specialized
- Performance: Should match or exceed control
- Convergence: Faster due to focused repetition

**Launch**:
```bash
cd experiments/BDH_Paper_85-L0
./launch_training.sh
```

## Setup Verification

### Curriculum ✅

**Shared curriculum**: `/home/todd/olympus/models/BDH/training-datasets/pedagogies/85_primitives_tight/`

```
Phase 0: 1,000 iterations (29 MB) - Primitives + syllables
Phase 1: 2,000 iterations (71 MB) - + 1K words
Phase 2: 2,000 iterations (95 MB) - + 1K more words
Phase 3: 1,500 iterations (100 MB) - + 3K words + sentences
Phase 4: 1,500 iterations (100 MB) - Cycle 2
Phase 5: 1,500 iterations (100 MB) - Cycle 3
Phase 6: 4,000 iterations (160 MB) - Paragraphs + definitions
Phase 7: 6,500 iterations (245 MB) - Long-form text

Total: 20,000 iterations, ~900 MB
```

**Both experiments symlinked**:
- `BDH_Paper_85-Control/data` → `85_primitives_tight/` ✅
- `BDH_Paper_85-L0/data` → `85_primitives_tight/` ✅

### Training Scripts ✅

**Both experiments have**:
- `code/train.py` - Training script (adapted from BDH_Paper_256-L0) ✅
- `code/bdh_topk.py` - BDH model with top-k support ✅
- `code/topk_constraint.py` - Top-k constraint function ✅
- `code/dataset.py` - Multi-phase dataset loader ✅
- `launch_training.sh` - Launch script ✅

**Differences**:
```python
# BDH_Paper_85-Control
config = BDHConfig(
    layer0_topk=None  # UNCONSTRAINED
)

# BDH_Paper_85-L0
config = BDHConfig(
    layer0_topk=85  # CONSTRAINED
)
```

### Expected Metrics

**Tracked automatically**:
- Loss, accuracy (traditional)
- Layer 0 active neuron count (BDH-specific)
- Layer-wise activation patterns
- GPU utilization, memory
- Hebbian sparsity, D_eff, β (Conveyance Framework)

**Dashboard integration**:
- Both experiments write `metrics.jsonl` to `runs/TIMESTAMP/`
- Unified dashboard auto-discovers experiments
- Launch dashboard: `python3 -m src.utils.dashboard.app --port 8080`

## Launch Instructions

### Option A: Launch Both Sequentially

```bash
cd /home/todd/olympus/models/BDH

# Launch Control first
experiments/BDH_Paper_85-Control/launch_training.sh

# Wait ~30 sec for initialization, then launch Treatment
experiments/BDH_Paper_85-L0/launch_training.sh

# Launch dashboard
python3 -m src.utils.dashboard.app --port 8080
# Access: http://localhost:8080
```

### Option B: Launch One at a Time

```bash
cd /home/todd/olympus/models/BDH

# Launch Control OR Treatment
experiments/BDH_Paper_85-Control/launch_training.sh
# OR
experiments/BDH_Paper_85-L0/launch_training.sh

# Launch dashboard
python3 -m src.utils.dashboard.app --port 8080
```

### Monitoring

**Training logs**:
```bash
tail -f experiments/BDH_Paper_85-Control/training.log
tail -f experiments/BDH_Paper_85-L0/training.log
```

**Dashboard**:
```bash
python3 -m src.utils.dashboard.app --port 8080
# Access at: http://localhost:8080
```

**GPU monitoring**:
```bash
watch -n 1 nvidia-smi
```

## Research Questions

1. **Primitive utilization**: Does top-k=85 achieve 95-100% utilization?
2. **Convergence speed**: Does tight curriculum + constraint converge faster?
3. **Performance**: Does constrained model match/exceed unconstrained?
4. **Primitive clarity**: Are representations cleaner with constraint?
5. **Generalization**: How do models perform on held-out benchmarks?

## Expected Timeline

**Iterations**: 20,000 total
- Previous experiments: ~45K iterations in ~4 hours
- These experiments: ~20K iterations → **~2 hours** per experiment

**Total runtime**: 2-4 hours (sequential launch)

## Success Criteria

**Control (Baseline)**:
- Layer 0 utilization: <10% (diffuse activation)
- Converges to acceptable loss
- Provides baseline for comparison

**Treatment (Constrained)**:
- Layer 0 utilization: ≥95% (80-85/85 neurons active)
- Loss ≤ Control (same or better performance)
- Convergence at ≤20K iterations
- Clean primitive representations visible in metrics

## Files Ready

```
experiments/BDH_Paper_85-Control/
├── README.md              ✅
├── EXPERIMENT_NOTES.md    ✅
├── launch_training.sh     ✅ (executable)
├── code/
│   ├── train.py           ✅ (configured for unconstrained)
│   ├── bdh_topk.py        ✅
│   ├── topk_constraint.py ✅
│   └── dataset.py         ✅
├── data/                  ✅ (symlink to 85_primitives_tight)
└── runs/                  ✅ (ready for outputs)

experiments/BDH_Paper_85-L0/
├── README.md              ✅
├── EXPERIMENT_NOTES.md    ✅
├── launch_training.sh     ✅ (executable)
├── code/
│   ├── train.py           ✅ (configured for top-k=85)
│   ├── bdh_topk.py        ✅
│   ├── topk_constraint.py ✅
│   └── dataset.py         ✅
├── data/                  ✅ (symlink to 85_primitives_tight)
└── runs/                  ✅ (ready for outputs)

training-datasets/pedagogies/85_primitives_tight/
├── README.md              ✅
├── phase0/curriculum.jsonl ✅ (1,000 iterations)
├── phase1/curriculum.jsonl ✅ (2,000 iterations)
├── phase2/curriculum.jsonl ✅ (2,000 iterations)
├── phase3/curriculum.jsonl ✅ (1,500 iterations)
├── phase4/curriculum.jsonl ✅ (1,500 iterations)
├── phase5/curriculum.jsonl ✅ (1,500 iterations)
├── phase6/curriculum.jsonl ✅ (4,000 iterations)
└── phase7/curriculum.jsonl ✅ (6,500 iterations)
```

**Status**: ✅ **ALL SYSTEMS GO - READY TO LAUNCH**
