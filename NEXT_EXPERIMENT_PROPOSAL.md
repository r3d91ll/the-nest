# Experiment Proposal: 95-Primitive Refinement

**Date**: 2025-11-08
**Status**: Proposed for next experiment run (after current experiments complete)
**Author**: Analysis from BDH_Paper_256-L0 iteration 31,000

---

## Executive Summary

Current experiments (BDH_Paper_500M and BDH_Paper_256-L0) use **189 visual primitives**, but analysis shows the model only activates **~84 neurons** at Layer 0. This mismatch indicates **noise from unused primitives**.

**Proposal**: Refine primitive set to **95 ASCII characters** (standard printable ASCII: 32-126), removing 94 extended Latin characters that are unused in the English/programming curriculum.

---

## Problem Statement

### Current Configuration

**Primitive Set**: 189 visual primitives
- 95 printable ASCII (32-126): English, digits, punctuation, programming symbols
- 94 extended Latin (161-172, 174-255): ¡¢£¤¥...àáâ...ÿ

**Observed Behavior** (BDH_Paper_256-L0, iteration 31,000):
- Layer 0 active neurons: **84** (expected: 189)
- Layer 0 utilization: **44.4%** (84/189)
- ~105 neurons remain dormant

### Root Cause Analysis

**Extended Latin characters (94 total) are noise**:
1. **Not present in curriculum**: Phase 1-3 contain English prose, math, programming, philosophy
2. **No Spanish/French/German**: Curriculum is English-only
3. **No use case**: Characters like ñ, ü, é, ç never appear in training data
4. **Wasted capacity**: Model reserves slots for primitives it will never learn

**ASCII primitives (95 total) match curriculum**:
1. **English prose**: A-Z, a-z, space, punctuation (72 chars)
2. **Math**: Digits 0-9, operators +, -, *, /, =, <, >, (, ), [, ] (7 chars)
3. **Programming**: #, $, %, &, @, \, ^, _, `, {, |, }, ~ (16 chars)
4. **Total expected usage**: 72 + 7 + 16 = **95 characters**

**Current 84 active neurons**: Model has learned common prose (72) + partial programming symbols (~12), hasn't encountered all code examples yet.

---

## Proposed Experiments

### Experiment Pair: 95-Primitive Clean Curriculum

**Goal**: Test if removing noise (94 unused extended Latin) improves:
1. Layer 0 primitive formation (higher utilization)
2. Convergence speed (less wasted capacity)
3. Final performance (tighter bottleneck = better compositional learning)

---

## Experiment 1: BDH_Paper_95-Control

**Control Group** (Unconstrained Layer 0)

### Configuration

```python
# Model architecture (same as BDH_Paper_500M)
n_embd = 1024
n_layer = 16
n_head = 16
vocab_size = 256  # Full byte vocabulary (unchanged)

# Layer 0 constraint
layer0_topk = None  # Unconstrained (natural ReLU activation)

# Training
block_size = 256
batch_size = 1
learning_rate = 0.0001
max_iters = 100000
device = "cuda:0"
```

### Curriculum

**Primitive Set**: 95 ASCII (32-126)
- Space: 1
- Punctuation/symbols: 22
- Digits: 10
- Uppercase: 26
- Lowercase: 26
- Programming symbols: 10

**Preamble** (prepended to every training example):
```
 !"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\]^_`abcdefghijklmnopqrstuvwxyz{|}~
```

**Content**: Same as current experiments (Phase 1-3)
- Phase 1: Foundations (primitives + 10K vocab + math tables)
- Phase 2: Literacy (Alice + GSM8K + Ubuntu Dialogue)
- Phase 3: Logic (Descartes + Linux + BrainTeaser)

### Expected Outcomes

- Layer 0 active neurons: **Variable** (unconstrained, likely 1000-5000)
- Layer 0 utilization: **N/A** (no constraint)
- Convergence: Baseline for comparison

---

## Experiment 2: BDH_Paper_95-L0

**Treatment Group** (Layer 0 constrained to 95 primitives)

### Configuration

```python
# Model architecture (same as BDH_Paper_256-L0)
n_embd = 1024
n_layer = 16
n_head = 16
vocab_size = 256  # Full byte vocabulary (unchanged)

# Layer 0 constraint
layer0_topk = 95  # Top-k constraint (95 ASCII primitives)

# Training
block_size = 256
batch_size = 1
learning_rate = 0.0001
max_iters = 100000
device = "cuda:1"
```

### Curriculum

**Primitive Set**: 95 ASCII (32-126) - **IDENTICAL to control**

**Preamble**: Same 95-character sequence

**Content**: Same Phase 1-3 curriculum

### Expected Outcomes

- Layer 0 active neurons: **~90-95** (near 100% utilization)
- Layer 0 utilization: **95-100%** (all primitives used)
- Convergence: **Faster** than unconstrained (tighter bottleneck forces specialization)
- Final loss: **Lower** than unconstrained (better primitive reuse)

---

## Hypothesis

### Primary Hypothesis

**Reducing primitives from 189 → 95 (removing extended Latin noise) will**:

1. **Increase Layer 0 utilization**: From 44% (84/189) to 95-100% (90-95/95)
2. **Improve convergence speed**: Model learns 95 primitives faster than 189
3. **Improve final performance**: Tighter bottleneck = better compositional learning
4. **Eliminate dead neurons**: All 95 primitives map to curriculum content

### Null Hypothesis

The primitive count (189 vs 95) has no significant effect on:
- Layer 0 utilization
- Convergence speed
- Final loss

### Falsification Criteria

**Hypothesis is FALSE if**:
1. Layer 0 utilization remains <80% with 95 primitives
2. Convergence speed is not faster than 189-primitive version
3. Final loss is not lower than 189-primitive version

---

## Technical Implementation

### File Structure

```
experiments/
├── BDH_Paper_95-Control/           # New experiment (control)
│   ├── README.md                   # Experiment design
│   ├── EXPERIMENT_NOTES.md         # Implementation log
│   ├── code/
│   │   ├── train.py                # Training script (no top-k)
│   │   ├── dataset.py              # Dataset loader
│   │   └── bdh_topk.py             # Top-k model (unused for control)
│   ├── data_95primitives/          # Curriculum data
│   │   ├── phase1/
│   │   ├── phase2/
│   │   └── phase3/
│   └── runs/                       # Training outputs
│
└── BDH_Paper_95-L0/                # New experiment (treatment)
    ├── README.md                   # Experiment design
    ├── EXPERIMENT_NOTES.md         # Implementation log
    ├── code/
    │   ├── train.py                # Training script (top-k=95)
    │   ├── dataset.py              # Dataset loader
    │   └── bdh_topk.py             # Top-k model
    ├── data_95primitives/          # Curriculum data (SHARED)
    └── runs/                       # Training outputs
```

### Curriculum Generation

**Script**: `/home/todd/olympus/models/BDH/rebuild_curriculum_95.py`

```python
def get_ascii_primitives():
    """Get the 95 printable ASCII primitives (32-126)."""
    return list(range(32, 127))

def rebuild_phase(input_file: Path, output_file: Path):
    """Rebuild curriculum with 95-primitive preamble."""
    primitives = get_ascii_primitives()
    byte_preamble = ''.join([chr(i) for i in primitives])

    # Load existing content
    examples = load_jsonl(input_file)

    # Rebuild each example
    rebuilt = []
    for text in examples:
        # Strip old preamble (first 189 chars)
        content = text[189:].strip()

        # Add new preamble (95 chars)
        new_text = byte_preamble + ' ' + content
        rebuilt.append({'text': new_text})

    # Write JSONL
    write_jsonl(output_file, rebuilt)
```

**Usage**:
```bash
cd /home/todd/olympus/models/BDH
python3 rebuild_curriculum_95.py
```

**Output**:
- `experiments/BDH_Paper_95-Control/data_95primitives/phase1/curriculum.jsonl`
- `experiments/BDH_Paper_95-Control/data_95primitives/phase2/curriculum.jsonl`
- `experiments/BDH_Paper_95-Control/data_95primitives/phase3/curriculum.jsonl`

(Same data used for both control and treatment via symlink)

### Training Script Updates

**BDH_Paper_95-Control** (`train.py`):
```python
# Config
C = BDHConfig(
    n_embd=1024,
    n_layer=16,
    n_head=16,
    vocab_size=256,
    # NO layer0_topk constraint
)

# Data directory
DATA_DIR = Path(__file__).parent.parent / "data_95primitives"
```

**BDH_Paper_95-L0** (`train.py`):
```python
# Config
C = BDHConfig(
    n_embd=1024,
    n_layer=16,
    n_head=16,
    vocab_size=256,
    layer0_topk=95  # CHANGED from 189 to 95
)

# Data directory
DATA_DIR = Path(__file__).parent.parent / "data_95primitives"
```

**InstrumentedBDH** (both experiments):
```python
# Apply top-k constraint on Layer 0 (FOR METRICS COLLECTION)
if level == 0 and hasattr(C, 'layer0_topk'):
    x_sparse = apply_topk_constraint(x_sparse, k=C.layer0_topk)
```

---

## Success Metrics

### Primary Metrics (BDH_Paper_95-L0 vs BDH_Paper_256-L0)

**Layer 0 Utilization**:
- **Current** (189 primitives): 84/189 = 44.4%
- **Target** (95 primitives): 90-95/95 = 95-100%

**Convergence Speed**:
- **Measure**: Iterations to reach 95% of final loss
- **Expectation**: 95-primitive converges faster

**Final Performance**:
- **Measure**: Loss at iteration 100,000
- **Expectation**: 95-primitive achieves lower loss

### Secondary Metrics

**Dead Neurons**:
- **Current**: ~105 neurons never activate (189 - 84)
- **Target**: <5 neurons inactive (95 - 90)

**Primitive Diversity** (at iteration 100,000):
- **Measure**: Entropy of Layer 0 activation distribution
- **Expectation**: Higher entropy (all primitives equally used)

**Compositional Learning** (Layers 1-15):
- **Measure**: Layer activation diversity
- **Expectation**: Higher-layer neurons build richer compositions from stable 95 primitives

---

## Resource Requirements

### Compute

- **2 GPUs**: cuda:0 (control), cuda:1 (treatment)
- **Duration**: ~12-16 hours per experiment (100k iterations @ 350 tokens/sec)
- **VRAM**: ~18 GB per GPU (same as current experiments)

### Storage

- **Curriculum data**: ~1.4 GB per experiment (can share via symlink)
- **Checkpoints**: ~2 GB per experiment (every 10k iterations)
- **Metrics**: ~5 MB per experiment
- **Total**: ~5-7 GB

### Timeline

**Day 1** (after current experiments complete):
1. Wait for BDH_Paper_500M and BDH_Paper_256-L0 to finish (or reach 100k iterations)
2. Create curriculum with `rebuild_curriculum_95.py` (~30 minutes)
3. Setup experiment folders and configs (~30 minutes)
4. Launch both experiments (evening)

**Day 2**:
5. Monitor convergence via unified dashboard
6. Compare Layer 0 utilization metrics

**Day 3**:
7. Analyze results
8. Compare to 189-primitive baseline

---

## Decision Points

### If 95-Primitive Experiment Succeeds

**Criteria for success**:
- Layer 0 utilization >90%
- Faster convergence than 189-primitive
- Lower final loss than 189-primitive

**Next steps**:
1. **Adopt 95-primitive as standard** for all future experiments
2. **Investigate tight curriculum**: Reduce dataset size for multi-epoch training
3. **Scale block size**: Test with block_size=1024 or 2048
4. **Multi-language**: Add Spanish/French to test if extended Latin becomes useful

### If 95-Primitive Experiment Fails

**Criteria for failure**:
- Layer 0 utilization remains <80%
- No improvement in convergence
- No improvement in final loss

**Root cause analysis**:
1. **Dataset mismatch**: Curriculum doesn't actually use all 95 primitives
2. **Top-k too tight**: Model needs more capacity than 95
3. **Dead neuron problem**: Initialization issue, not primitive count

**Next steps**:
1. Analyze which primitives are NOT activating
2. Sample curriculum to verify all 95 appear
3. Try intermediate value (e.g., top-k=110)

---

## Risk Mitigation

### Risk 1: Curriculum Still Has Noise

**Risk**: Even 95 ASCII includes symbols not in curriculum (e.g., ~, `, |)

**Mitigation**:
- Run frequency analysis on Phase 1-3 JSONL files
- Count actual character usage
- If needed, create "85-primitive" variant (remove 10 rarest)

### Risk 2: Block Size Limitation Hides Effect

**Risk**: block_size=256 is too small to see primitive reuse benefits

**Mitigation**:
- Document this limitation in EXPERIMENT_NOTES.md
- Plan follow-up with block_size=1024 once 95-primitive is validated

### Risk 3: Training Instability

**Risk**: Tighter top-k constraint causes gradient issues

**Mitigation**:
- Monitor grad_norm in metrics
- If grad_norm spikes, reduce learning rate
- Keep checkpoints every 5k iterations for recovery

---

## Comparison to Current Experiments

### What Changes

| Parameter | Current (189) | Proposed (95) | Reason |
|-----------|--------------|---------------|--------|
| Primitive count | 189 | 95 | Remove extended Latin noise |
| Preamble length | 189 chars | 95 chars | Shorter, cleaner |
| layer0_topk | 189 | 95 | Match primitive count |
| Expected L0 utilization | 44% (84/189) | 95% (90/95) | All primitives used |

### What Stays The Same

- Model architecture (1024D, 16 layers, 16 heads)
- Vocabulary size (256 bytes)
- Training config (lr=0.0001, max_iters=100k)
- Curriculum content (Phase 1-3 same text)
- Hardware (cuda:0 control, cuda:1 treatment)

**Key point**: This is a **minimal change** - only primitive set refinement. Everything else identical for controlled comparison.

---

## References

### Current Experiments

- **BDH_Paper_500M**: `/home/todd/olympus/models/BDH/experiments/BDH_Paper_500M/`
- **BDH_Paper_256-L0**: `/home/todd/olympus/models/BDH/experiments/BDH_Paper_256-L0/`

### Analysis

- **Observation**: BDH_Paper_256-L0 iteration 31,000 shows 84 active neurons
- **Primitive count analysis**: `/home/todd/olympus/models/BDH/ENGLISH_95_PRIMITIVES.txt`

### Related Documents

- **Training pipeline architecture**: `/home/todd/olympus/models/BDH/TRAINING_PIPELINE_ARCHITECTURE.md`
- **BDH metrics guide**: `/home/todd/olympus/models/BDH/src/models/BDH_METRICS_GUIDE.md`
- **Pedagogy README**: `/home/todd/olympus/models/BDH/training-datasets/pedagogies/README.md`

---

## Appendix A: 95 ASCII Primitives

**Range**: 32-126 (printable ASCII)

**Characters**:
```
 !"#$%&'()*+,-./0123456789:;<=>?@ABCDEFGHIJKLMNOPQRSTUVWXYZ[\]^_`abcdefghijklmnopqrstuvwxyz{|}~
```

**Breakdown**:
- Space: ` ` (1)
- Punctuation: `!"#$%&'()*+,-./:;<=>?@[\]^_`{|}~` (32)
- Digits: `0123456789` (10)
- Uppercase: `ABCDEFGHIJKLMNOPQRSTUVWXYZ` (26)
- Lowercase: `abcdefghijklmnopqrstuvwxyz` (26)

**Total**: 95 characters

**Removed from 189**:
- Control characters (0-31): 32 removed
- DEL (127): 1 removed
- Extended control (128-159): 32 removed
- NBSP (160): 1 removed
- Extended Latin (161-172, 174-255): 94 removed
- SHY (173): 1 removed

**Total removed**: 161 characters

---

## Appendix B: Launch Commands

**After current experiments complete**, run:

```bash
# Terminal 1 - Control (95-primitive, unconstrained Layer 0)
cd /home/todd/olympus/models/BDH/experiments/BDH_Paper_95-Control/code
source ../../../venv/bin/activate
python3 train.py --clean-start --device cuda:0 --max-iters 100000 --lr 0.0001

# Terminal 2 - Treatment (95-primitive, Layer 0 top-k=95)
cd /home/todd/olympus/models/BDH/experiments/BDH_Paper_95-L0/code
source ../../../venv/bin/activate
python3 train.py --clean-start --device cuda:1 --max-iters 100000 --lr 0.0001

# Terminal 3 - Dashboard (monitor both)
cd /home/todd/olympus/models/BDH
source venv/bin/activate
python3 -m src.utils.dashboard.app --port 8080
# Access: http://localhost:8080
```

---

## Sign-Off

**Prepared by**: Claude Code (BDH analysis session)
**Date**: 2025-11-08
**Ready for review**: Yes
**Ready for implementation**: After current experiments complete

**Next action**: User approval, then implement curriculum rebuild script
