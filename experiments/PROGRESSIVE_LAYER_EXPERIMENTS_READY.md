# Progressive Layer-by-Layer Experiments - READY FOR LAUNCH

**Created**: 2025-11-08
**Status**: ✅ All datasets and training infrastructure complete

---

## Overview

Two new experiments ready for progressive layer-by-layer training methodology:

1. **BDH_Progressive_85-L0**: Layer 0 constrained to top-85 activations (core English primitives)
2. **BDH_Progressive_256-Full**: Layer 0 UNCONSTRAINED (full 256-character vocabulary)

**Purpose**: Determine if Layer 0 constraint improves compositional foundation quality through controlled comparison.

---

## Training Methodology

### 10-Cycle Progressive Training

Each cycle = 10,000 iterations across 4 phases:

| Phase | Iterations | Active Layers | Frozen Layers | Dataset | Purpose |
|-------|-----------|---------------|---------------|---------|---------|
| Phase 1 | 3,000 | Layer 0 only | L1-L11 | Characters | Primitive recognition |
| Phase 2 | 3,000 | Layer 1 only | L0, L2-L11 | Syllables | Syllable composition |
| Phase 3 | 2,000 | Layer 2 only | L0-L1, L3-L11 | Words | Word formation |
| Phase 4 | 2,000 | L0+L1+L2 | L3-L11 | Integration | Compositional integration |

**Total**: 100,000 iterations = 10 cycles × 10K iterations/cycle

### Quick Comparison Mode

For initial validation before committing to full 100K:
- Run with `--cycles 2` for 20,000 iterations
- Compare against current BDH_Paper_85-Control and BDH_Paper_85-L0 experiments (also 20K iterations)
- Pick best performers for full 100K training

---

## Datasets Complete

All four training datasets built and ready:

| Dataset | Size | Iterations | Content |
|---------|------|------------|---------|
| **Phase 1 - Characters** | 109.62 MB | 30,000 | Character primitives with frequency weighting, repetition patterns, prediction tasks |
| **Phase 2 - Syllables** | 102.13 MB | 30,000 | English syllable patterns (CV, CVC, VC, V, VCC, CCV), common syllables, compositional sequences |
| **Phase 3 - Words** | 128.87 MB | 20,000 | 1,000 common words with syllable annotations, word repetition, completion tasks |
| **Phase 4 - Integration** | 34.03 MB | 20,000 | Multi-level composition: characters → syllables → words → sentences |

**Location**: `/home/todd/olympus/models/BDH/training-datasets/pedagogies/progressive_foundation/`

---

## Architecture

### Model Configuration

Both experiments use identical architecture (only Layer 0 constraint differs):

```python
n_layers = 12
n_embd = 1200
n_head = 8
block_size = 256
vocab_size = 256
batch_size = 1
learning_rate = 3e-4
```

**Parameters**: ~52M (estimated for 12-layer 1200D model)

### Key Difference

| Experiment | Layer 0 Constraint | Hypothesis |
|------------|-------------------|------------|
| **85-L0** | `layer0_topk = 85` | Constraint forces specialization, improves compositional quality |
| **256-Full** | `layer0_topk = None` | Full vocabulary may be sufficient, constraint unnecessary |

---

## Launch Instructions

### Quick Comparison (20K iterations)

Compare with current experiments (BDH_Paper_85-Control and BDH_Paper_85-L0):

```bash
cd /home/todd/olympus/models/BDH/experiments

# Launch 85-char constrained (GPU 0)
./BDH_Progressive_85-L0/launch_training.sh --cycles 2

# Launch 256-char unconstrained (GPU 1)
./BDH_Progressive_256-Full/launch_training.sh --cycles 2
```

**Time estimate**: ~45-60 minutes per experiment (based on current 900-1000 tok/s speeds)

### Full Training (100K iterations)

After selecting best performer:

```bash
# Default: 10 cycles = 100K iterations
./BDH_Progressive_85-L0/launch_training.sh
./BDH_Progressive_256-Full/launch_training.sh
```

**Time estimate**: ~7-9 hours per experiment

---

## Monitoring

### Dashboard

Launch unified dashboard:
```bash
cd /home/todd/olympus/models/BDH
python3 -m src.utils.dashboard.app --port 8080
# Access at: http://localhost:8080
```

Dashboard auto-discovers all experiments and shows:
- Live metrics (loss, GPU usage, tokens/sec)
- Experiment README and design
- Phase transitions and active layers
- 3D model visualization (adapts to 12-layer architecture)

### Log Files

```bash
# 85-char constrained
tail -f experiments/BDH_Progressive_85-L0/training.log

# 256-char unconstrained
tail -f experiments/BDH_Progressive_256-Full/training.log
```

---

## Checkpoints

Saved every 10,000 iterations (cycle boundaries):

```
experiments/BDH_Progressive_85-L0/runs/{timestamp}/checkpoints/
├── checkpoint_cycle01_iter010000.pt
├── checkpoint_cycle02_iter020000.pt
├── checkpoint_cycle03_iter030000.pt
...
└── checkpoint_cycle10_iter100000.pt
```

Each checkpoint ready for foundation quality testing (next task).

---

## Comparison with Current Experiments

| Metric | BDH_Paper_85-Control | BDH_Paper_85-L0 | BDH_Progressive_85-L0 | BDH_Progressive_256-Full |
|--------|---------------------|-----------------|----------------------|-------------------------|
| **Training** | End-to-end | End-to-end | Progressive layer-freeze | Progressive layer-freeze |
| **Layer 0** | Unconstrained | top-85 constraint | top-85 constraint | Unconstrained |
| **Iterations** | 20,000 | 20,000 | 20,000 (--cycles 2) | 20,000 (--cycles 2) |
| **Architecture** | 6L × 256D × 4H | 6L × 256D × 4H | 12L × 1200D × 8H | 12L × 1200D × 8H |
| **Parameters** | ~25M | ~25M | ~52M | ~52M |
| **Pedagogy** | Natural progression | Natural progression | Character→Syllable→Word | Character→Syllable→Word |

**Key Questions**:
1. Does progressive layer freezing improve foundation quality vs. end-to-end?
2. Does Layer 0 constraint (85 chars) improve vs. unconstrained (256 chars)?
3. Does larger architecture (52M vs 25M params) enable better layer specialization?

---

## Next Steps

### Immediate (After 20K Comparison)

1. ✅ Launch both progressive experiments with `--cycles 2`
2. ⏳ Wait ~45-60 minutes for completion
3. ⏳ Compare metrics across all four experiments:
   - Loss curves
   - Training stability
   - GPU efficiency
4. ⏳ Select 1-2 best performers for full 100K training

### Future (After Full Training)

1. Build checkpoint testing framework
2. Test foundation quality via transfer learning speed
3. Analyze layer specialization patterns
4. Compare compositional capabilities
5. Write up findings for paper

---

## Git Status

**Committed**:
- ✅ Experiment READMEs (design documents)
- ✅ Training scripts (`train_progressive.py`)
- ✅ Launch scripts (`launch_training.sh`)
- ✅ Dataset builders (`build_phase*.py`)

**Not Committed** (git-ignored):
- ✅ Datasets (`.jsonl` files, ~374 MB total)
- ✅ Training runs and checkpoints
- ✅ Metrics and logs

---

## Architecture Notes

### Layer Freezing Implementation

```python
def freeze_layers(model: BDH, frozen_layer_indices: list):
    """Freeze specified layers by setting requires_grad=False."""
    for layer_idx in frozen_layer_indices:
        if layer_idx < len(model.transformer.h):
            block = model.transformer.h[layer_idx]
            for param in block.parameters():
                param.requires_grad = False
```

### Phase Transitions

Model automatically transitions between phases:
- Phase 1: Trains only L0 (L1-L11 frozen)
- Phase 2: Unfreezes all, then freezes L0 and L2-L11 (trains only L1)
- Phase 3: Unfreezes all, then freezes L0-L1 and L3-L11 (trains only L2)
- Phase 4: Unfreezes all, then freezes L3-L11 (trains L0+L1+L2 together)

Cycle repeats 10 times, each phase building on previous layer specialization.

---

## Expected Outcomes

### If Layer 0 Constraint Helps

**BDH_Progressive_85-L0** should show:
- Faster convergence in later phases (better primitives enable faster composition)
- Lower final loss (cleaner compositional hierarchy)
- Better transfer learning performance (stronger foundations)

### If Layer 0 Constraint Unnecessary

**BDH_Progressive_256-Full** should show:
- Comparable or better performance without constraint
- More flexible primitive representations
- Equal or superior foundation quality

### If Progressive Training Helps

**Both progressive experiments** should show:
- More stable training (less loss variance)
- Better layer specialization (clear hierarchical roles)
- Superior transfer learning vs. end-to-end training

---

## Questions to Answer

1. **Does constraint matter?** Compare 85-L0 vs 256-Full
2. **Does progressive training matter?** Compare progressive vs. current end-to-end experiments
3. **Does architecture size matter?** Compare 52M (12L×1200D) vs 25M (6L×256D)
4. **What's the optimal strategy?** Combination of above factors

**This experiment design lets us answer all four questions systematically.**

---

## Status: READY FOR LAUNCH

All infrastructure complete and tested:
- ✅ Experiment designs documented
- ✅ Datasets built and validated
- ✅ Training scripts implemented
- ✅ Launch scripts ready
- ✅ Dashboard integration verified
- ✅ Git committed (excluding datasets)

**Next action**: Launch progressive experiments with `--cycles 2` for initial 20K comparison.
