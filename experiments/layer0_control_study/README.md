# Layer 0 Control Study: Validating the Primitive Constraint Hypothesis

## Research Question

**Does constraining Layer 0 to 256 active neurons improve learning compared to unconstrained activation?**

This is the foundational experiment that validates the entire Layer 0 primitive constraint hypothesis before exploring different constraint strategies (spiral vs random).

## Hypothesis

**Primary Hypothesis**: Constraining Layer 0 to 256 active neurons (1.56% of 16,384 total) creates a primitive bottleneck that improves learning efficiency and convergence compared to unconstrained activation.

**Mechanism**: The constraint forces the model to:
1. Learn a compact set of fundamental primitives at Layer 0
2. Build hierarchical representations from these primitives in higher layers
3. Achieve better generalization through compositional learning

**Alternative Hypothesis (Null)**: The constraint is merely a handicap that limits model capacity and degrades performance.

---

## Experimental Design

### Two-Model Comparison

| Model | Layer 0 Strategy | Active Neurons (Layer 0) | Description |
|-------|------------------|--------------------------|-------------|
| **Control** | No Constraint | ~16,384 (100%) | All neurons active (ReLU only) |
| **Experimental** | Random Top-K | 256 (1.56%) | Dynamic top-k selection each forward pass |

**Key Difference**: The ONLY difference between models is the Layer 0 constraint. All other hyperparameters, architecture, and training procedures are identical.

### Training Procedure

**Dataset**: bdh_phase3_pretraining (PostgreSQL)
- 10,000 iterations (fixed order, seed=42)
- Hierarchical curriculum (Levels 0-9)
- Same iteration order for both models

**Convergence Target**: 90% convergence (auto-stop)
- Tracks: `(initial_loss - current_loss) / initial_loss * 100`
- Stops when convergence ≥ 90% (prevents overfitting)

**Identical Training**:
- Learning rate: 3e-4
- Batch size: 1 (403M parameters)
- Optimizer: AdamW (β1=0.9, β2=0.95, weight_decay=0.1)
- Max iterations: 100,000 (trip wire)

---

## Methodology

### Model Architecture

**12-Layer Hierarchical BDH** (~403M parameters):
- **n_layer**: 12
- **n_embd**: 1024
- **n_head**: 16
- **mlp_internal_dim_multiplier**: 128
- **vocab_size**: 256 (byte-level)
- **dropout**: 0.1

**Layer Structure**:
- **Layer 0**: Input layer
  - Control: All 16,384 neurons active (100%)
  - Experimental: 256 neurons active (1.56%)
- **Layers 1-10**: Hierarchical reasoning layers
- **Layer 11**: Output layer (consolidation)

### Layer 0 Constraint Implementation

**Control (No Constraint)**:
```python
config = BDHConfig(
    n_layer=12,
    n_embd=1024,
    n_head=16,
    layer0_constraint_enabled=False,  # NO CONSTRAINT
    dropout=0.1
)
```

**Experimental (Random Top-K)**:
```python
config = BDHConfig(
    n_layer=12,
    n_embd=1024,
    n_head=16,
    layer0_constraint_enabled=True,   # CONSTRAINT ON
    layer0_strategy='random',         # Top-k selection
    dropout=0.1
)
```

**Random Strategy** (in forward pass):
```python
if level == 0 and layer0_constraint_enabled:
    # Top-k selection (best 256 neurons)
    k = 256
    topk_values, topk_indices = torch.topk(x_sparse, k, dim=-1)
    mask = torch.zeros_like(x_sparse)
    mask.scatter_(-1, topk_indices, 1.0)
    x_sparse = x_sparse * mask  # Only 256 neurons active
```

### Hardware Configuration

**Parallel Execution**:
- **Control (No Constraint)**: GPU 0 (CUDA:0), Port 8054 (dashboard)
- **Experimental (Random 256)**: GPU 1 (CUDA:1), Port 8055 (dashboard)

**Resources**:
- 2× NVIDIA RTX 4090 (24GB each)
- Batch size: 1 (403M parameters per model)

---

## Metrics and Monitoring

### Primary Metrics

**Convergence Speed**:
- Iterations to 90% convergence
- Time to convergence (minutes)
- Learning curve shape

**Final Performance**:
- Final loss at 90% convergence
- Final convergence percentage
- Loss stability (variance in final 100 iterations)

**Layer Statistics** (every 50 iterations):
- Active neuron counts per layer
- Sparsity patterns across layers
- Layer 0 activation concentration (experimental only)

### Secondary Metrics

**Training Efficiency**:
- GPU memory usage
- Iterations per second
- Time per iteration

**Generalization Indicators**:
- Loss volatility over time
- Convergence smoothness
- Layer activation stability

### Dashboard Integration

**Live Monitoring** (centralized dashboard):
- Real-time loss curves (side-by-side comparison)
- Convergence tracking
- Layer activation heatmaps
- GPU utilization

**Launch**:
```bash
# Automatic monitoring (both experiments)
python -m src.utils.dashboard.live_monitor --auto --port 8054  # Control
python -m src.utils.dashboard.live_monitor --auto --port 8055  # Experimental
```

---

## Expected Outcomes

### Success Criteria

**Hypothesis Confirmed** if experimental (256 constraint) shows:
- ✅ Faster convergence (fewer iterations to 90%)
- ✅ Lower final loss at convergence
- ✅ More stable training (lower loss variance)
- ✅ Better layer activation patterns (hierarchical specialization)

**Hypothesis Rejected** if control (no constraint) shows:
- ❌ Faster convergence
- ❌ Lower final loss
- ❌ Equal or better performance

### Predicted Results

**Hypothesis: Constraint Improves Learning**

**Control (No Constraint)**:
- Iterations to 90%: ~5,000-7,000
- Final loss: ~0.15-0.20
- Convergence: Slower, more volatile
- Layer activation: Distributed, less hierarchical

**Experimental (Random 256)**:
- Iterations to 90%: ~3,500-4,500 (25-35% faster)
- Final loss: ~0.08-0.12 (40% better)
- Convergence: Faster, smoother
- Layer activation: Clear hierarchy, primitive-driven

**Reasoning**:
1. Constraint forces primitive learning at Layer 0
2. Higher layers build compositions from primitives
3. Bottleneck prevents memorization, forces generalization
4. Hierarchical structure emerges naturally

### Null Result Scenarios

**No Significant Difference**:
- Both models converge at similar rates and final loss
- Constraint has minimal impact (architecture may not exploit bottleneck)
- Need to investigate curriculum composition

**Constraint Hurts Performance**:
- Control converges faster with lower loss
- Constraint is a handicap that limits capacity
- Hypothesis fundamentally wrong - need to reconsider architecture

---

## Comparison to Related Experiments

### Why This Is Different

**Previous Experiments**:
- `hierarchical_spiral/` - Assumed constraint is beneficial, tested fixed geometry
- `hierarchical_random/` - Assumed constraint is beneficial, tested dynamic selection

**This Experiment**:
- **First validation** of whether constraint itself helps
- **Proper scientific control** - only variable is Layer 0 constraint
- **Baseline for all future work** - if constraint hurts, all other experiments invalid

### Logical Sequence (Correct Order)

**Should have been done in this order**:
1. ✅ **This experiment** - Validate constraint hypothesis (control vs experimental)
2. ⏳ If constraint helps → Test strategies (spiral vs random vs others)
3. ⏳ If strategy differences found → Test grokking on best strategy
4. ⏳ Scale up to larger models

**What we actually did** (out of order):
1. ❌ Tested spiral vs random without validating constraint itself
2. Now fixing: Going back to establish baseline

---

## Implementation Notes

### File Structure

```
layer0_control_study/
├── README.md                    # This file
├── code/
│   ├── train.py                # Training script (reuses phase3 code)
│   └── launch_dual.sh          # Parallel launch for both models
├── data/
│   └── iteration_order.json    # Symlink to phase3 iteration order
└── runs/
    ├── control_no_constraint_YYYYMMDD_HHMMSS/
    │   ├── config.json
    │   ├── metrics.jsonl
    │   ├── checkpoints/
    │   └── figures/
    └── experimental_random256_YYYYMMDD_HHMMSS/
        ├── config.json
        ├── metrics.jsonl
        ├── checkpoints/
        └── figures/
```

### Code Reuse

**Reuse existing training script** from `hierarchical_random/train.py`:
- Already supports `--strategy` argument
- Pass `--strategy none` for control (no constraint)
- Pass `--strategy random` for experimental (256 constraint)

**Only need**:
- Launch script to run both in parallel
- Analysis script to compare results

### Configuration Differences

**Control**:
```python
config = BDHConfig(
    n_layer=12,
    n_embd=1024,
    n_head=16,
    mlp_internal_dim_multiplier=128,
    vocab_size=256,
    layer0_constraint_enabled=False,  # <-- KEY DIFFERENCE
    dropout=0.1
)
```

**Experimental**:
```python
config = BDHConfig(
    n_layer=12,
    n_embd=1024,
    n_head=16,
    mlp_internal_dim_multiplier=128,
    vocab_size=256,
    layer0_constraint_enabled=True,   # <-- KEY DIFFERENCE
    layer0_strategy='random',
    dropout=0.1
)
```

---

## Launch Procedure

### Pre-Flight Checklist

Before running:
- [ ] PostgreSQL database `bdh_phase3_pretraining` accessible
- [ ] Iteration order file: `phase3_hierarchical_curriculum/iteration_order.json`
- [ ] Both GPUs available (GPU 0 and GPU 1)
- [ ] Ports 8054 and 8055 available for dashboards
- [ ] Previous runs archived (hierarchical_spiral, hierarchical_random)

### Launch Commands

**Option 1: Dual Launch (Recommended)**
```bash
cd experiments/layer0_control_study/code
./launch_dual.sh
```

**Option 2: Manual Sequential Launch**
```bash
cd experiments/layer0_control_study/code
source ../../../venv/bin/activate

# Control (No Constraint) - GPU 0
python ../../../experiments/hierarchical_random/train.py \
    --strategy none \
    --device-id 0 \
    --batch-size 1 \
    --lr 0.0003 \
    --max-iters 100000 \
    --output-dir ../runs \
    --iteration-order-file ../data/iteration_order.json \
    --clean-start

# Wait, then launch Experimental (Random 256) - GPU 1
python ../../../experiments/hierarchical_random/train.py \
    --strategy random \
    --device-id 1 \
    --batch-size 1 \
    --lr 0.0003 \
    --max-iters 100000 \
    --output-dir ../runs \
    --iteration-order-file ../data/iteration_order.json \
    --clean-start
```

---

## Post-Experiment Analysis

### Comparative Metrics

**To be collected**:

| Metric | Control (No Constraint) | Experimental (Random 256) | Difference |
|--------|-------------------------|---------------------------|------------|
| Iterations to 90% | ? | ? | ? |
| Time to convergence | ? | ? | ? |
| Final loss | ? | ? | ? |
| Final convergence % | ? | ? | ? |
| Loss variance (final 100) | ? | ? | ? |
| GPU memory usage | ? | ? | ? |

### Analysis Scripts

**To be created after results**:
```
code/
├── compare_convergence.py       # Compare learning curves
├── analyze_layer_activations.py # Layer-wise analysis
└── visualize_baseline.py        # Publication figures
```

### Expected Outputs

**Figures** (saved to `runs/{model}/figures/`):
1. `convergence_comparison.png` - Side-by-side loss curves
2. `layer_activation_comparison.png` - Layer 0 activation patterns
3. `training_efficiency.png` - Iterations/time to convergence
4. `hypothesis_validation.png` - Summary dashboard

**Final Report** (`RESULTS.md`):
- Hypothesis verdict (confirmed/rejected)
- Quantitative comparison
- Layer activation analysis
- Recommendations for future experiments

---

## Critical Success Factors

**This experiment is the foundation for all Layer 0 constraint research**:

1. **If constraint improves learning**:
   - ✅ Validates primitive bottleneck hypothesis
   - ✅ Justifies spiral vs random comparison
   - ✅ Proceed with grokking experiments
   - ✅ Scale to larger models

2. **If constraint degrades learning**:
   - ❌ Hypothesis fundamentally wrong
   - ❌ All previous experiments (spiral, random) are invalid comparisons
   - ❌ Need to reconsider architecture completely
   - ❌ May need different bottleneck approach

3. **If no significant difference**:
   - ⚠️ Constraint may not matter with current curriculum
   - ⚠️ Need to investigate curriculum composition
   - ⚠️ May need harder tasks to see constraint benefit

---

## Timeline Estimate

**Expected Runtime**:
- Control (No Constraint): 3,000-5,000 iterations (~1-2 hours to 90%)
- Experimental (Random 256): 3,500-4,500 iterations (~1.5-2 hours to 90%)
- **Total**: 2-4 hours for both models (parallel execution)

**Shorter than spiral/random** because:
- Both models should converge faster than spiral (spiral was slowest at 4,280 iterations)
- Control has full capacity, should converge quickly
- Random already proven to converge fast (3,658 iterations)

---

## References

**Related Experiments**:
- `experiments/hierarchical_random/` - Random constraint (91.1% converged, 3,658 iters) - **TO BE VALIDATED**
- `experiments/hierarchical_spiral/` - Spiral constraint (90.1% converged, 4,280 iters) - **TO BE VALIDATED**
- `experiments/phase3_hierarchical_curriculum/` - Original curriculum design

**Theory**:
- Hebbian Learning: "The Dragon Hatchling" (arXiv:2509.26507)
- Bottleneck Representations: "Information Bottleneck Theory" (Tishby et al.)
- Compositional Learning: "Building Machines That Learn and Think Like People" (Lake et al.)

---

## Author Notes

**Design Date**: 2025-11-04

**Experiment Status**: ⏳ Design phase (awaiting user approval)

**Critical Importance**: This is the foundational control experiment that validates the entire Layer 0 constraint research program.

**Next Steps**:
1. ✅ Design complete (this README)
2. ⏳ User review and approval
3. ⏳ Create launch script (reuse existing train.py)
4. ⏳ Launch both models in parallel
5. ⏳ Monitor to 90% convergence (~2-4 hours)
6. ⏳ Comparative analysis
7. ⏳ Determine if constraint hypothesis is valid

**If Hypothesis Confirmed**:
- Proceed with spiral vs random comparison (already done, but now validated)
- Continue with grokking experiments
- Scale to larger models

**If Hypothesis Rejected**:
- Reconsider architecture
- Investigate why constraint doesn't help
- May need different bottleneck approach or curriculum

**Scientific Rigor**: This is how we should have started. Better late than never - establishing proper baseline now.
