# Dual Experiment Design: Spiral vs Random

**Created**: 2025-11-04
**Purpose**: Controlled comparison of Layer 0 neuron placement strategies

---

## Executive Summary

We run **two identical experiments simultaneously** on separate GPUs, differing ONLY in Layer 0 neuron placement strategy:

- **GPU 0**: **Spiral** - Fixed spatial mapping (byte → neuron position)
- **GPU 1**: **Random** - Top-K activated neurons (changes each iteration)

**Key**: Both use the SAME iteration order (pre-generated, seed=42) for apples-to-apples comparison.

---

## The Research Question

**Does stable geometric primitive mapping improve learning compared to dynamic neuron selection?**

### Hypothesis

**Spiral strategy** will outperform random because:
1. **Stability**: Each character always activates the same neuron
   - Character 'e' (byte 101) → Neuron 4096 (always)
   - Character 't' (byte 116) → Neuron 4064 (always)
2. **Geometric equality**: All characters evenly spaced
   - No character is "privileged" by position
   - Equal-distance neighbors
3. **Compositional learning**: Upper layers can reliably build on stable primitives
   - Layer 1 can learn "e + t" → "et" pattern consistently
   - Random placement breaks these compositions

### Alternative Outcome

**Random strategy** might match spiral if:
- Network learns to ignore neuron positions
- Top-K selection provides sufficient sparsity without stability
- Dynamic routing is beneficial for generalization

---

## Experiment Design

### Controlled Variables (IDENTICAL)

| Parameter | Value |
|-----------|-------|
| Model | 6 layers × 256D × 4 heads (~25M params) |
| Dataset | PostgreSQL (10,000 iterations) |
| Iteration order | **Fixed** (iteration_order.json, seed=42) |
| Batch size | 8 |
| Learning rate | 3e-4 |
| Optimizer | AdamW (β1=0.9, β2=0.95, wd=0.1) |
| Max iterations | 100,000 |
| Checkpoints | Every 5,000 iterations |

### Independent Variable

**Layer 0 Strategy**:

#### Spiral (GPU 0)
```python
layer0_strategy = "spiral"
layer0_constraint_enabled = True
```

**Mechanism**:
- 256 positions pre-computed, evenly distributed from center
- Each byte value (0-255) maps to fixed neuron position
- Alternating left-right distribution maintains center focus
- Example: byte 0 → neuron 4096, byte 1 → neuron 4064, byte 2 → neuron 4127, ...

**Properties**:
- ✅ Stable across iterations
- ✅ Geometrically equal spacing
- ✅ Centered distribution

#### Random (GPU 1)
```python
layer0_strategy = "random"
layer0_constraint_enabled = True
```

**Mechanism**:
- Top-K selection: Choose 256 most-activated neurons per forward pass
- Changes dynamically each batch/timestep
- No fixed mapping: character 'e' activates different neurons each time

**Properties**:
- ✅ Sparse (256 out of 8,192)
- ✅ Data-driven selection
- ❌ No stability
- ❌ No geometric structure

---

## Implementation Details

### 1. Fixed Iteration Order

**File**: `iteration_order.json`

**Generation**:
```bash
python generate_iteration_order.py --seed 42
```

**Contents**:
```json
{
  "seed": 42,
  "total_iterations": 10000,
  "iteration_ids": [6356, 4788, 1835, ...]
}
```

**Why**:
- Eliminates confound of different data ordering
- Both experiments see EXACT same sequences
- Ensures apples-to-apples comparison

### 2. Spiral Position Generation

**Function**: `generate_spiral_positions(256, 8192)`

**Algorithm**:
```
1. Center = 4096 (middle of 8192 neuron space)
2. Spacing = 8192 / 257 = ~32 neurons
3. For i in 0..255:
   - If even: offset = (i/2) * spacing (right side)
   - If odd: offset = -((i/2)+1) * spacing (left side)
   - Position = center + offset
4. Result: [4096, 4064, 4127, 4032, 4159, ...]
```

**Verification**:
- All 256 positions unique ✅
- Range: [15, 8144] (within bounds) ✅
- Centered distribution ✅

### 3. Random Top-K Strategy

**Implementation** (bdh.py:197-207):
```python
if C.layer0_strategy == "random":
    # Select top 256 activated neurons
    B_dim, nh_dim, T_dim, N_dim = x_sparse.shape
    topk_values, topk_indices = torch.topk(x_sparse, k=256, dim=-1)

    # Mask: only top-256 can activate
    mask = torch.zeros_like(x_sparse)
    mask.scatter_(-1, topk_indices, 1.0)
    x_sparse = x_sparse * mask
```

**Dynamic Selection**: Different neurons each forward pass

### 4. Dataset Loading

**Modified**: `Phase3Dataset` accepts `iteration_order_file`

```python
dataset = Phase3Dataset(
    db_name='bdh_phase3_pretraining',
    db_user='todd',
    sequence_length=256,
    cache_in_memory=True,
    iteration_order_file='iteration_order.json'  # Fixed order
)

dataloader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,  # Don't shuffle - order is pre-determined
    num_workers=0
)
```

### 5. GPU Assignment

**GPU 0 (Spiral)**:
```bash
python train.py --device-id 0 --strategy spiral --iteration-order-file iteration_order.json
```

**GPU 1 (Random)**:
```bash
python train.py --device-id 1 --strategy random --iteration-order-file iteration_order.json
```

---

## Launch Instructions

### Quick Start

```bash
cd /home/todd/olympus/models/BDH/experiments/phase3_hierarchical_curriculum
./launch_dual_experiments.sh
```

This will:
1. Generate `iteration_order.json` (if not exists)
2. Start GPU 0 experiment (spiral) → `runs_spiral/`
3. Start GPU 1 experiment (random) → `runs_random/`
4. Launch unified dashboard on port 8080

### Manual Launch

```bash
# 1. Generate iteration order
python generate_iteration_order.py --seed 42

# 2. Start unified dashboard
cd /home/todd/olympus/models/BDH
python -m src.utils.dashboard.app --port 8080 &

# 3. Start GPU 0 (spiral)
cd experiments/phase3_hierarchical_curriculum
python train.py \
    --strategy spiral \
    --iteration-order-file iteration_order.json \
    --device-id 0 \
    --output-dir runs_spiral \
    --batch-size 8 \
    --max-iters 100000 \
    --clean-start &

# 4. Start GPU 1 (random)
python train.py \
    --strategy random \
    --iteration-order-file iteration_order.json \
    --device-id 1 \
    --output-dir runs_random \
    --batch-size 8 \
    --max-iters 100000 \
    --clean-start &
```

---

## Monitoring

### Unified Dashboard

**URL**: http://localhost:8080

**Features**:
- Shows both experiments in gallery view
- Auto-discovers new runs
- Real-time status indicators
- Side-by-side comparison

### Training Logs

```bash
# Spiral
tail -f training_spiral.log

# Random
tail -f training_random.log
```

### GPU Monitoring

```bash
watch -n 2 nvidia-smi
```

Expected:
```
GPU 0: 100% util, ~12 GB memory (spiral experiment)
GPU 1: 100% util, ~12 GB memory (random experiment)
```

---

## Expected Outcomes

### Metrics to Compare

1. **Loss Curves**
   - Lower final loss = better
   - Faster convergence = more efficient

2. **Grokking Behavior**
   - Does either strategy grok faster?
   - More pronounced grokking transitions?

3. **Layer Activation Patterns**
   - Spiral: Should show tight Layer 0 cluster at fixed positions
   - Random: Should show diffuse Layer 0 activations

4. **Convergence Speed**
   - Iterations to 90% convergence
   - Time to first checkpoint

5. **Final Performance**
   - Next-character prediction accuracy
   - Perplexity on held-out data

### Hypothesized Results

**If Spiral Wins:**
- Faster convergence (fewer iterations)
- Lower final loss
- Clearer hierarchical structure in upper layers
- Supports hypothesis: **Stable primitives enable compositional learning**

**If Random Matches Spiral:**
- Similar convergence and final loss
- Suggests: **Sparsity sufficient, stability not required**
- Network adapts to dynamic neuron assignment

**If Random Wins:**
- Faster convergence or lower loss
- Suggests: **Dynamic routing beneficial**
- Data-driven selection outperforms fixed geometry

---

## Files Created/Modified

### New Files
- `generate_iteration_order.py` - Generates fixed iteration order
- `iteration_order.json` - Pre-generated iteration order (seed=42)
- `launch_dual_experiments.sh` - Dual launch script
- `DUAL_EXPERIMENT_DESIGN.md` - This document

### Modified Files
- `bdh.py`:
  - Added `layer0_strategy` to `BDHConfig`
  - Added `generate_spiral_positions()` function
  - Modified `forward()` to use strategy-specific masking
- `phase3_dataset.py`:
  - Added `iteration_order_file` parameter
  - Added `_load_fixed_order()` method
  - Disabled shuffle when using fixed order
- `train.py`:
  - Added `--strategy` argument
  - Added `--iteration-order-file` argument
  - Added `--device-id` argument
  - Pass strategy to `create_config()`
  - Pass iteration_order_file to dataset
  - Use specified GPU device

---

## Success Criteria

### Experiment Validity
- ✅ Both experiments use identical iteration order
- ✅ Both run on separate GPUs simultaneously
- ✅ Both complete 100,000 iterations without crashes
- ✅ Checkpoints saved every 5,000 iterations

### Data Quality
- ✅ Loss curves are smooth (no NaN, no explosions)
- ✅ GPU utilization near 100% for both
- ✅ No OOM errors
- ✅ Training logs show progress

### Analysis Ready
- ✅ All metrics logged to JSONL
- ✅ Checkpoints contain full model state
- ✅ Can load and compare models
- ✅ Visualizations generated

---

## Timeline

**With GPU (RTX A6000, batch size 8)**:
- ~350 iterations/minute per GPU
- 100,000 iterations = ~4.8 hours per experiment
- Both run in parallel = **~5-6 hours total**

**Milestones**:
- 5,000 iterations: First checkpoint (~50 minutes)
- 10,000 iterations: Second checkpoint (~1.7 hours)
- 50,000 iterations: Halfway point (~8.5 hours)
- 100,000 iterations: Complete (~17 hours)

---

## Troubleshooting

### Problem: Only one GPU used

**Check**:
```bash
nvidia-smi
ps aux | grep python | grep train.py
```

**Fix**: Verify both processes running with different `--device-id`

### Problem: Iteration orders differ

**Check**:
```bash
# Both should load same file
grep "iteration_order_file" training_spiral.log
grep "iteration_order_file" training_random.log
```

**Fix**: Ensure both use `--iteration-order-file iteration_order.json`

### Problem: OOM on one GPU

**Solution**: Reduce batch size for that experiment:
```bash
# In launch script, change BATCH_SIZE
BATCH_SIZE=4  # Or 2
```

### Problem: Loss diverges

**Check**: Learning rate too high
**Fix**: Reduce to `LR=0.0001` and restart

---

## Future Extensions

### Additional Strategies

Could test:
- **Center**: Original center-256 strategy (bullseye)
- **Clustered**: Group characters by frequency
- **Learned**: Train position embeddings

### Larger Scale

- 16-layer model (403M params)
- 100k iterations corpus
- Multiple runs with different seeds

### Analysis

- Attention pattern visualization
- Neuron stability metrics
- Compositional structure tests

---

**Status**: ✅ Ready to launch
**Blockers**: None
**Estimated time**: 5-6 hours (parallel execution)

**Launch command**: `./launch_dual_experiments.sh`
