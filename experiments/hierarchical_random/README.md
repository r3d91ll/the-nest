# Hierarchical Random: Top-K Dynamic Selection

**Experiment**: Layer 0 constraint with dynamic neuron selection
**Created**: 2025-11-04
**GPU**: 1
**Status**: Ready to launch

---

## Hypothesis

**Dynamic primitive selection enables adaptive learning and better optimization.**

By selecting the top-k 256 most activated neurons at each iteration, we hypothesize that:

1. Model learns to "choose" its own optimal primitives
2. Flexibility enables better adaptation to data patterns
3. Emergent geometric relationships develop naturally
4. Final convergence reaches lower loss than fixed geometry

---

## Layer 0 Strategy: Random (Top-K)

**Dynamic Top-K Selection**:

- At each iteration, select the top-k 256 **most activated** neurons
- Different bytes may activate different neuron positions over time
- Model has flexibility to adapt primitive representations
- Neuron selection changes dynamically based on activation strength

**Implementation**:

```python
if level == 0 and layer0_constraint_enabled:
    if strategy == "random":
        topk_values, topk_indices = torch.topk(x_sparse, k=256, dim=-1)
        mask = torch.zeros_like(x_sparse)
        mask.scatter_(-1, topk_indices, 1.0)
        x_sparse = x_sparse * mask
```

**Key Characteristic**: **Dynamic adaptation** - byte 'A' may activate different neurons over time

---

## Comparison: Spiral vs Random

| Aspect | Spiral (GPU 0) | Random (This Experiment) |
|--------|----------------|---------------------------|
| **Neuron Selection** | Fixed 256 positions | Top-k 256 most activated |
| **Determinism** | Fully deterministic | Dynamic per iteration |
| **Geometry** | Preserved spatial relationships | Emergent relationships |
| **Hypothesis** | Stability → faster convergence | Flexibility → better final loss |

**Controlled Variables**:

- ✅ Same dataset (PostgreSQL, 10k iterations)
- ✅ Same iteration order (`iteration_order.json`, seed=42)
- ✅ Same hyperparameters (batch=8, lr=3e-4)
- ✅ Same model architecture (6L × 256D × 4H, 25M params)
- ✅ Same auto-stop criteria (90% convergence)

**Only Difference**: Layer 0 neuron placement strategy

---

## Expected Outcomes

### If Random Wins (Lower Final Loss / Faster Convergence)

**Interpretation**: Dynamic adaptation is beneficial

- Flexibility to adjust primitive selection improves optimization
- Top-k allows model to "choose" its own primitives
- Suggests learned primitives > hand-designed geometry
- May indicate importance of adaptive capacity in neural architectures

### If Spiral Wins (Lower Final Loss / Faster Convergence)

**Interpretation**: Stable geometric primitives are beneficial

- Fixed spatial relationships enable efficient learning
- Predictable Layer 0 geometry helps higher layers
- Suggests importance of "geometric prior" in architecture design
- May indicate value of deterministic primitive placement

### If Equivalent Performance

**Interpretation**: Layer 0 constraint matters, placement strategy doesn't

- The 256-neuron bottleneck is the key factor
- How we select those neurons is less important
- Suggests compression > specific geometric arrangement
- Both strategies may converge to similar effective representations

---

## Architecture

**Model**: BDH (Baby Dragon Hatchling)

- **Layers**: 6
- **Embedding Dimension**: 256
- **Attention Heads**: 4
- **MLP Internal Dim**: 256 × 128 = 32,768
- **Vocab Size**: 256 (byte-level)
- **Total Parameters**: 25,296,896
- **Layer 0 Constraint**: Enabled (random/top-k strategy)

**Training Configuration**:

- **Batch Size**: 8
- **Learning Rate**: 3e-4
- **Max Iterations**: 100,000 (auto-stops at 90% convergence)
- **Checkpoint Interval**: 5,000 iterations
- **Sequence Length**: 256 tokens

---

## Dataset

**Source**: PostgreSQL (`bdh_phase3_pretraining`)

- **Total Iterations**: 10,000 (pre-populated)
- **Corpus Size**: ~27 MB
- **Documents**: 72 (Wikipedia science, Project Gutenberg)
- **Pedagogy**: Biomimetic arithmetic primitive (×, -, +, ÷ cycling)
- **Iteration Order**: Fixed (`iteration_order.json`, seed=42)

**Curriculum Structure**:

```
Iteration 0-2499:    Multiplication (×)
Iteration 2500-4999: Subtraction (-)
Iteration 5000-7499: Addition (+)
Iteration 7500-9999: Division (÷)
```

---

## Auto-Stop Convergence

**Criteria**: 90% convergence (automatic)

**Calculation**:

```
Convergence % = ((Initial Loss - Current Loss) / Initial Loss) × 100
```

**Tracking**:

- Baseline loss set at iteration 10 (for stability)
- Moving average window: 100 iterations (smooth out noise)
- Check starts: Iteration 1000
- Stops when: `convergence >= 90.0%`

**Example**:

```
Initial loss (iter 10): 2.0134
Current loss (iter 5234): 0.2013
Convergence: ((2.0134 - 0.2013) / 2.0134) × 100 = 90.0%
→ Auto-stops at iteration 5,234
```

---

## Launch

**Start Training**:

```bash
cd /home/todd/olympus/models/BDH/experiments/hierarchical_random
./launch.sh
```

**Monitor**:

```bash
tail -f training.log
```

**Check GPU**:

```bash
nvidia-smi
# Expect GPU 1 at 100% utilization, ~12GB memory
```

**Dashboard** (separate):

```bash
cd /home/todd/olympus/models/BDH
python -m src.utils.dashboard.app --port 8080
```

---

## Output Structure

```
hierarchical_random/
├── README.md              # This file
├── launch.sh              # Training launcher
├── train.py               # Training script
├── phase3_dataset.py      # Dataset loader
├── iteration_order.json   # Fixed shuffle order
├── data/                  # Symlink to corpus
├── training.log           # Training output
└── runs/
    └── run_YYYYMMDD_HHMMSS/
        ├── metrics.jsonl     # For dashboard
        ├── config.json       # Model config
        ├── README.md         # Auto-generated
        └── checkpoints/
            ├── checkpoint_iter_5000.pt
            ├── checkpoint_iter_10000.pt
            └── checkpoint_latest.pt
```

---

## Key Metrics (Logged to `metrics.jsonl`)

**Every iteration**:

- `iteration`: Iteration number
- `timestamp`: Unix timestamp
- `loss`: Training loss
- `lr`: Learning rate
- `elapsed_time`: Seconds since start
- `epoch`: Current epoch
- `convergence_pct`: Convergence percentage

**At convergence** (final entry):

- All above metrics
- `converged`: true (indicates auto-stop)

---

## Success Criteria

1. **Training completes** without errors
2. **Reaches 90% convergence** (auto-stops)
3. **Metrics logged** continuously to `metrics.jsonl`
4. **Comparison available** with Spiral experiment (GPU 0)

**Analysis Questions**:

- Which strategy converges first?
- Which achieves lower final loss?
- Which has smoother loss trajectory?
- Does top-k selection provide optimization advantages?
- How do primitive representations differ between strategies?

---

## Related Documentation

- **Phase 3 Design**: `../phase3_hierarchical_curriculum/README.md`
- **Auto-Stop Feature**: `../phase3_hierarchical_curriculum/AUTO_STOP_CONVERGENCE.md`
- **Layer 0 Implementation**: `../phase3_hierarchical_curriculum/LAYER0_CONSTRAINT_IMPLEMENTATION.md`
- **Dual Experiment Design**: `../phase3_hierarchical_curriculum/DUAL_EXPERIMENT_DESIGN.md`

---

**Status**: ✅ Ready to launch
**Comparison Experiment**: `../hierarchical_spiral/` (GPU 0)
**Dashboard Integration**: Separate (see BDH dashboard documentation)
