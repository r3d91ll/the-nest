# Hierarchical Grokking: Curriculum Cycling on Converged Models

## Research Question

**Does curriculum cycling on converged hierarchical models induce grokking behavior? Does the Layer 0 constraint strategy (spiral vs random) affect grokking dynamics?**

## Hypothesis

Curriculum cycling on already-converged models will induce grokking, characterized by:
- Sudden drops in loss after extended cycling
- Improvements in convergence beyond the initial plateau
- Changes in layer activation patterns indicating deeper understanding

We hypothesize that the **random (top-k) strategy** may show different grokking patterns than the **spiral (fixed geometry)** strategy, potentially grokking faster due to its dynamic neuron selection.

---

## Experimental Design

### Phase 1: Pre-Training (COMPLETED)

Two models were trained to ~90% convergence using hierarchical curriculum:

| Model | Strategy | Checkpoint | Iterations | Loss | Convergence |
|-------|----------|------------|-----------|------|-------------|
| Random | Top-K Dynamic Selection | `hierarchical_random/runs/run_20251104_171159/checkpoint_iter_3658.pt` | 3,658 | 0.0908 | 91.1% |
| Spiral | Fixed Spatial Geometry | `hierarchical_spiral/runs/run_20251104_171156/checkpoint_iter_4280.pt` | 4,280 | 0.5502 | 90.1% |

**Key Finding**: Random strategy converged 17% faster with 84% lower loss.

### Phase 2: Grokking via Curriculum Cycling (THIS EXPERIMENT)

**Starting Point**: Load converged checkpoints from Phase 1

**Training Procedure**:
1. **Resume from converged checkpoint** (random or spiral)
2. **Curriculum cycling**: Repeatedly cycle through all 10k curriculum levels
3. **Cycle structure**: Each cycle = 10,000 iterations (complete curriculum pass)
4. **Maximum cycles**: 50 cycles (500k total iterations)
5. **Automatic stopping**: Stop when grokking indicators plateau

**Grokking Detection Criteria** (5 indicators):

1. **Loss Drop**: Sustained decrease >5% from plateau baseline
2. **Convergence Jump**: Improvement >2% beyond initial convergence
3. **Loss Variance Reduction**: 30% decrease in loss volatility
4. **Layer Activation Shift**: >15% change in active neuron distribution
5. **Cycle-over-Cycle Improvement**: 3+ consecutive cycles showing improvement

**Automatic Stopping**:
- Stop after 5 consecutive cycles with NO improvement (<0.5% change)
- Maximum 50 cycles (trip wire to prevent runaway training)

---

## Methodology

### Dataset

**Source**: bdh_phase3_pretraining PostgreSQL database
- **Size**: 10,000 iterations (fixed order, seed=42)
- **Composition**: Hierarchical curriculum (Levels 0-9)
- **Iteration Order**: `phase3_hierarchical_curriculum/iteration_order.json`

**Curriculum Structure**:
```
Level 0: Foundations (arithmetic primitives)
Level 1: Early Literacy (byte patterns, simple text)
Level 2: Intermediate Reasoning (structured data, JSON)
Level 3: Advanced Language (Shakespeare, natural language)
Level 4: Technical Domains (code, shell commands)
Level 5: Cross-Modal Integration (audio transcripts, multilingual)
Level 6-9: Abstract Reasoning (ARC puzzles, complexity scaling)
```

### Model Architecture

**12-Layer Hierarchical BDH** (~403M parameters):
- **n_layer**: 12
- **n_embd**: 1024
- **n_head**: 16
- **mlp_internal_dim_multiplier**: 128
- **vocab_size**: 256 (byte-level primitives)

**Layer Structure**:
- **Layer 0**: Input layer (256 active neurons from 16,384 total - 1.56% constraint)
- **Layers 1-10**: Hierarchical reasoning layers
- **Layer 11**: Output layer (consolidation)

**Layer 0 Strategies**:
1. **Spiral**: Fixed spatial geometry (256 neurons in spiral pattern)
2. **Random**: Dynamic top-k selection (best 256 neurons per forward pass)

### Hardware Configuration

**Parallel Execution**:
- **Random Model**: GPU 0 (CUDA:0), Port 8052 (dashboard)
- **Spiral Model**: GPU 1 (CUDA:1), Port 8053 (dashboard)

**Resources**:
- 2× NVIDIA RTX 4090 (24GB each)
- Batch size: 1 (403M parameters per model)

---

## Metrics and Monitoring

### Training Metrics

Logged every iteration to `metrics.jsonl`:

**Core Metrics**:
- `iteration`: Absolute iteration count (continues from checkpoint)
- `cycle`: Current cycle number (iteration // 10000)
- `loss`: Training loss
- `convergence_pct`: Convergence percentage
- `lr`: Learning rate

**Grokking Indicators**:
- `grokking_detected`: Boolean flag
- `grokking_cycle`: Cycle where grokking was first detected
- `loss_drop_pct`: Percentage drop from baseline
- `convergence_improvement`: Delta from initial convergence

**Layer Statistics** (every 50 iterations):
- `layer_activations`: Active neuron counts per layer
- `layer_sparsity`: Sparsity percentage per layer
- `layer0_active`: Specifically track Layer 0 constraint

**System Metrics**:
- `gpu_util`: GPU utilization %
- `gpu_mem_used`: GPU memory used (MB)
- `elapsed_time`: Total training time (seconds)

### Dashboard Integration

**Live Monitoring** (centralized dashboard):
- Real-time loss curves with cycle markers
- Convergence tracking beyond initial plateau
- Grokking detection visualization
- Layer activation heatmaps
- Side-by-side comparison (random vs spiral)

**Launch**:
```bash
# Automatic monitoring (both experiments)
python -m src.utils.dashboard.live_monitor --auto --port 8052  # Random
python -m src.utils.dashboard.live_monitor --auto --port 8053  # Spiral
```

---

## Expected Outcomes

### Success Criteria

**Grokking Confirmed** if:
- ✅ 3+ grokking indicators triggered within same cycle window
- ✅ Convergence improves beyond initial plateau (>93% for random, >92% for spiral)
- ✅ Loss drop sustained for 5+ consecutive cycles
- ✅ Layer activation patterns show measurable shift

### Predicted Results

**Hypothesis 1**: Both models will exhibit grokking behavior
- Expected grokking cycle: 5-15 cycles (50k-150k iterations)
- Expected convergence improvement: 2-5% beyond initial plateau

**Hypothesis 2**: Random strategy groks faster than spiral
- Random expected grokking cycle: 5-10
- Spiral expected grokking cycle: 10-20
- Reasoning: Dynamic neuron selection allows faster adaptation

**Hypothesis 3**: Layer activation patterns shift post-grokking
- Pre-grokking: Distributed activation across all layers
- Post-grokking: Increased specialization, concentrated activation in specific layers
- Layer 6 analysis: Expect >20% change in active neuron count

### Null Result Scenarios

**No Grokking Detected**:
- Models may already be at optimal convergence (no room for grokking)
- Curriculum cycling may not be sufficient stimulus for grokking
- 50 cycles may be insufficient (but trip wire prevents runaway)

**Inconclusive Results**:
- Marginal improvements (<2%) not meeting grokking thresholds
- High variance in metrics obscuring true signal
- Strategy differences too small to distinguish

---

## Comparison to Related Experiments

### Differences from Phase 2 Grokking Study

**Phase 2** (`phase2_grokking_study/`):
- Used 16L × 1024D × 16H model (403M params)
- Trained from scratch, then cycled after 95% convergence
- Included cross-modal reasoning (ARC + OS commands + audio)

**This Experiment**:
- Uses 12L × 1024D × 16H model (403M params)
- Starts from pre-converged checkpoints (90-91%)
- Focuses on hierarchical curriculum impact
- **Direct comparison**: Spiral vs Random Layer 0 strategies

### Novelty

**Unique Contributions**:
1. **First grokking test of Layer 0 constraint strategies**
2. **Dual-model parallel comparison** (spiral vs random simultaneously)
3. **Pre-convergence baseline** (models already trained to plateau)
4. **Hierarchical curriculum cycling** (10k iterations, 10 levels)

---

## Implementation Notes

### File Structure

```
hierarchical_grokking/
├── README.md                    # This file
├── code/
│   ├── train_grokking.py       # Main training script (resume from checkpoint)
│   ├── grokking_detector.py    # 5-criteria detection logic
│   └── launch_dual.sh          # Launch both models in parallel
├── data/
│   └── iteration_order.json    # Symlink to phase3 iteration order
└── runs/
    ├── random_grokking_YYYYMMDD_HHMMSS/
    │   ├── config.json
    │   ├── metrics.jsonl
    │   ├── checkpoints/
    │   └── figures/
    └── spiral_grokking_YYYYMMDD_HHMMSS/
        ├── config.json
        ├── metrics.jsonl
        ├── checkpoints/
        └── figures/
```

### Centralized Utilities

**Use existing utilities**:
```python
from src.utils import (
    add_clean_start_argument,
    handle_clean_start,
    generate_experiment_readme,
)
```

### Checkpoint Resume

**Load from converged checkpoints**:
```python
# Random model
checkpoint_path = "experiments/hierarchical_random/runs/run_20251104_171159/checkpoints/checkpoint_iter_3658.pt"

# Spiral model
checkpoint_path = "experiments/hierarchical_spiral/runs/run_20251104_171156/checkpoints/checkpoint_iter_4280.pt"
```

**Resume training**:
- Continue iteration counter (e.g., random starts at 3659)
- Reset optimizer state (fresh momentum for grokking)
- Track cycles separately (cycle 0 = iterations 0-9999, cycle 1 = 10000-19999, etc.)

---

## Launch Procedure

### Pre-Flight Checklist

Before running:
- [ ] PostgreSQL database `bdh_phase3_pretraining` accessible
- [ ] Iteration order file: `phase3_hierarchical_curriculum/iteration_order.json`
- [ ] Converged checkpoints verified (random: 3658 iters, spiral: 4280 iters)
- [ ] Both GPUs available (GPU 0 and GPU 1)
- [ ] Ports 8052 and 8053 available for dashboards

### Launch Commands

**Option 1: Dual Launch (Recommended)**
```bash
cd experiments/hierarchical_grokking/code
./launch_dual.sh
```

**Option 2: Manual Launch (Sequential)**
```bash
# Terminal 1: Random model (GPU 0)
cd experiments/hierarchical_grokking/code
nohup python -u train_grokking.py \
    --checkpoint ../../hierarchical_random/runs/run_20251104_171159/checkpoints/checkpoint_iter_3658.pt \
    --strategy random \
    --device-id 0 \
    --max-cycles 50 \
    --output-dir ../runs \
    > ../random_training.log 2>&1 &

# Terminal 2: Spiral model (GPU 1)
cd experiments/hierarchical_grokking/code
nohup python -u train_grokking.py \
    --checkpoint ../../hierarchical_spiral/runs/run_20251104_171156/checkpoints/checkpoint_iter_4280.pt \
    --strategy spiral \
    --device-id 1 \
    --max-cycles 50 \
    --output-dir ../runs \
    > ../spiral_training.log 2>&1 &

# Terminal 3: Dashboard (random) - wait 480 seconds
sleep 480
cd /home/todd/olympus/models/BDH
python -m src.utils.dashboard.live_monitor \
    --experiment hierarchical_grokking/runs/random_grokking_YYYYMMDD_HHMMSS \
    --port 8052 \
    --host 0.0.0.0

# Terminal 4: Dashboard (spiral) - wait 480 seconds
sleep 480
cd /home/todd/olympus/models/BDH
python -m src.utils.dashboard.live_monitor \
    --experiment hierarchical_grokking/runs/spiral_grokking_YYYYMMDD_HHMMSS \
    --port 8053 \
    --host 0.0.0.0
```

### Monitoring

**Training Logs**:
```bash
tail -f experiments/hierarchical_grokking/random_training.log
tail -f experiments/hierarchical_grokking/spiral_training.log
```

**Dashboards**:
- Random: http://localhost:8052
- Spiral: http://localhost:8053

**GPU Monitoring**:
```bash
watch -n 1 nvidia-smi
```

---

## Post-Experiment Analysis

### Analysis Scripts

**To be created after results**:
```
code/
├── analyze_grokking_transitions.py  # Identify exact grokking points
├── compare_strategies.py            # Spiral vs random comparison
├── layer_shift_analysis.py          # Layer activation changes
└── visualize_grokking.py            # Publication-quality figures
```

### Expected Outputs

**Figures** (saved to `runs/{model}/figures/`):
1. `grokking_loss_curve.png` - Loss over cycles with grokking markers
2. `convergence_improvement.png` - Convergence beyond initial plateau
3. `layer_activation_shift.png` - Layer-wise activation changes
4. `strategy_comparison.png` - Side-by-side random vs spiral
5. `grokking_indicators_timeline.png` - 5 criteria over time

**Final Metrics** (`results/grokking_summary.json`):
```json
{
  "random": {
    "grokking_detected": true,
    "grokking_cycle": 8,
    "final_convergence": 94.2,
    "convergence_improvement": 3.1,
    "total_cycles": 15
  },
  "spiral": {
    "grokking_detected": true,
    "grokking_cycle": 12,
    "final_convergence": 93.5,
    "convergence_improvement": 3.4,
    "total_cycles": 20
  }
}
```

---

## References

**Related Experiments**:
- `experiments/phase1_text_enrichment/` - Initial hierarchical curriculum
- `experiments/phase2_grokking_study/` - Grokking via curriculum cycling
- `experiments/hierarchical_random/` - Random strategy pre-training (THIS CHECKPOINT)
- `experiments/hierarchical_spiral/` - Spiral strategy pre-training (THIS CHECKPOINT)

**Theory**:
- Grokking: "Delayed generalization in neural networks" (Power et al., 2022)
- Curriculum Learning: "Curriculum learning" (Bengio et al., 2009)
- Hebbian Learning: "The Dragon Hatchling" (arXiv:2509.26507)

---

## Author Notes

**Design Date**: 2025-11-04

**Experiment Status**: ⏳ Design phase (awaiting user approval)

**Next Steps**:
1. ✅ Design complete (this README)
2. ⏳ User review and approval
3. ⏳ Implement training scripts
4. ⏳ Launch dual experiments
5. ⏳ Monitor for grokking (estimated 2-8 hours per model)
6. ⏳ Post-experiment analysis

**Estimated Runtime**:
- Random model: 5-10 cycles to grok (50k-100k iterations, ~2-4 hours)
- Spiral model: 10-20 cycles to grok (100k-200k iterations, ~4-8 hours)
- Total: 4-12 hours for both models (parallel execution)

**Critical Success Factors**:
- Converged checkpoints load correctly
- Grokking detection logic accurately identifies transitions
- 50-cycle trip wire prevents runaway if no grokking occurs
- Dashboard monitoring captures real-time dynamics
