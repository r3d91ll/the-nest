# Phase 1 Revised: Unified Curriculum to Convergence

**Status**: Ready to start
**GPU**: cuda:0
**Expected Duration**: 1-2 days
**Created**: 2025-11-02

## Motivation

The original Phase 1 (liberal_education) showed **0% accuracy on ARC benchmarks** after 45k iterations. This catastrophic failure reveals fundamental flaws in the training paradigm:

1. **Sequential curriculum**: Levels trained one at a time → model never learned to integrate knowledge
2. **Shifting weights**: Distribution changed during training → "moving target" problem
3. **Per-level convergence**: Model memorized individual levels instead of generalizing

**Result**: A model that memorized patterns within each level but failed to generalize across the unified distribution.

## Research Question

**Can a model trained on a unified curriculum with uniform sampling achieve reasonable performance when stopped at convergence (without extended grokking training)?**

This experiment provides:
- **Proper baseline** for comparing against Phase 2 grokking results
- **Test of unified curriculum approach** at convergence
- **Quick validation** (1-2 days vs 7-10 days for grokking)

## Experimental Design

### Core Approach

**Unified Curriculum** (identical to Phase 2):
- All 6 levels loaded simultaneously
- Uniform sampling weights: `[0.17, 0.17, 0.17, 0.17, 0.16, 0.16]`
- Consistent data distribution throughout training
- No sequential progression, no shifting weights

**Stop Condition**: Convergence (NOT grokking)
- Training stops when validation loss plateaus
- Much faster than waiting for grokking (if it occurs)
- Gives us a "standard training" baseline

### Convergence Detection

Training stops when **ANY** of these criteria met:

1. **Loss Plateau**: Val loss change < 1% over 500 iterations
2. **Asymptotic Approach**: Val loss ≤ 95% of estimated asymptote
3. **Safety Limit**: 50,000 iterations (prevent runaway training)

**Key difference from Phase 2**: We stop early, Phase 2 continues until grokking.

### Curriculum Levels

Same 6-level hierarchy as Phase 2:

1. **Level 0-1**: Basic arithmetic (addition, subtraction, multiplication)
2. **Level 2-3**: Cross-modal pattern recognition (ARC puzzles)
3. **Level 4**: Symbolic reasoning (OS commands)
4. **Level 5**: Code comprehension (Python examples)

**Uniform weights**: Each level sampled equally throughout training.

## Comparison to Other Experiments

| Experiment | Curriculum | Stop Condition | Duration | GPU | Status |
|------------|-----------|----------------|----------|-----|--------|
| **Phase 1 Original** | Sequential, shifting | Per-level convergence | 3 days | cuda:0 | ❌ Failed (0% ARC) |
| **Phase 1 Revised** (this) | Unified, uniform | Convergence | 1-2 days | cuda:0 | 🔄 Ready |
| **Phase 2 Grokking** | Unified, uniform | Grokking (≥3/5 criteria) | 7-10 days | cuda:1 | 🔄 Running |

**Hypothesis**: Phase 1 Revised should show non-zero performance (unlike original), but Phase 2 should exceed it after grokking.

## Dataset Composition

Uses same datasets as Phase 2 (symlinked):
- **Arithmetic**: `training-datasets/arithmetic/level{0-3}.jsonl`
- **ARC Puzzles**: `training-datasets/arc_puzzles/` (400 training puzzles)
- **OS Commands**: `training-datasets/os_commands/` (synthetic dataset)
- **Python Code**: `training-datasets/python_code_examples.jsonl`

**Total**: ~45,000 training examples across 6 levels

## Model Architecture

Identical to Phase 2 for fair comparison:

- **Parameters**: 403M (403,177,472)
- **Layers**: 16 transformer blocks
- **Embedding Dimension**: 1024
- **Attention Heads**: 16 heads × 64 dim/head
- **Vocabulary**: 256 (byte-level)
- **Context**: 256 tokens

## Training Configuration

```python
BATCH_SIZE = 1           # GPU memory constraint
BLOCK_SIZE = 256         # Context window
LEARNING_RATE = 1e-3     # AdamW optimizer
MAX_ITERS = 50000        # Safety limit (will stop earlier at convergence)
DEVICE = 'cuda:0'        # GPU 0 (Phase 2 uses GPU 1)

# Convergence thresholds
PLATEAU_THRESHOLD = 0.01     # 1% change
PLATEAU_WINDOW = 500         # iterations
ASYMPTOTE_RATIO = 0.95       # 95% of estimated asymptote
```

## Convergence Detection Algorithm

```python
def detect_convergence(val_losses, window=500, threshold=0.01):
    """
    Detect if validation loss has plateaued.

    Returns True if:
    - Recent window shows < 1% average change
    - Loss is decreasing or stable (not increasing)
    """
    if len(val_losses) < window:
        return False

    recent = val_losses[-window:]
    oldest = recent[0]
    newest = recent[-1]

    # Calculate percent change
    change = abs(newest - oldest) / oldest

    # Plateau if change < threshold AND not increasing
    return change < threshold and newest <= oldest * 1.01

def estimate_asymptote(val_losses, lookback=1000):
    """
    Estimate asymptotic loss using exponential moving average.
    """
    if len(val_losses) < lookback:
        return min(val_losses) * 0.9  # Optimistic estimate

    recent = val_losses[-lookback:]
    # Fit exponential decay curve
    # Return estimated asymptote
    return np.percentile(recent, 5)  # Assume bottom 5% is near asymptote
```

## Success Metrics

**Primary Goal**: Train model to convergence without catastrophic failure

**Success Criteria**:
- Val loss converges (doesn't diverge)
- Non-zero accuracy on benchmarks (unlike Phase 1 original)
- Model learns cross-modal representations

**Benchmark Targets** (realistic for convergence without grokking):
- **ARC**: 5-20% (much better than 0%)
- **GSM8K**: 10-30% (basic arithmetic reasoning)
- **MATH**: 5-15% (harder problems, lower expected)

**Key Comparison**: These should be **lower** than Phase 2 grokked model (if grokking works).

## Expected Outcomes

### Scenario 1: Convergence Success (Most Likely)
- Val loss plateaus around 1.0-1.5
- Benchmark accuracy: 5-20% (low but non-zero)
- Training completes in 1-2 days
- **Conclusion**: Unified curriculum works, but needs grokking for high performance

### Scenario 2: Fast Grokking (Possible)
- Model grokks before hitting convergence criteria
- Benchmark accuracy: 20-40%+ (unexpectedly high)
- **Conclusion**: Grokking can happen quickly, Phase 2's extended training unnecessary

### Scenario 3: Convergence Failure (Unlikely)
- Val loss doesn't plateau or diverges
- Benchmark accuracy still 0%
- **Conclusion**: Unified curriculum alone insufficient, need different approach

## Timeline

**Estimated Schedule**:
- **Day 0**: Launch training on GPU 0
- **Day 1-2**: Training to convergence
- **Day 2**: Convergence detected, training stops
- **Day 2**: Run benchmarks (baseline + rewards)
- **Day 3+**: Compare to Phase 2 (when it completes grokking)

**Parallel with Phase 2**:
- Phase 1 Revised finishes in 1-2 days
- Phase 2 continues running for 7-10 days total
- We benchmark Phase 1 results while Phase 2 is still grokking

## Dashboard Monitoring

Launch dashboard to monitor convergence:

```bash
cd /home/todd/olympus/models/BDH
python -m src.utils.dashboard.live_monitor \
    --experiment phase1_unified_convergence/runs/RUN_NAME \
    --port 8050
```

Dashboard shows:
- Real-time loss curves
- Convergence detection status
- Estimated time to convergence
- System metrics (GPU, RAM)

## Launch Instructions

```bash
cd /home/todd/olympus/models/BDH/experiments/phase1_unified_convergence

# Launch with dashboard
./launch_with_dashboard.sh

# Or manual launch
cd code
python train_convergence.py
```

## Post-Training

Once convergence detected:

1. **Benchmark evaluation** (baseline):
   ```bash
   cd /home/todd/olympus/models/BDH
   ./benchmarks/launch_baseline_benchmark.sh \
       experiments/phase1_unified_convergence/runs/RUN_NAME/checkpoint_final.pt \
       all "" cuda:0 8050
   ```

2. **Benchmark with rewards**:
   ```bash
   ./benchmarks/launch_reward_benchmark.sh \
       experiments/phase1_unified_convergence/runs/RUN_NAME/checkpoint_final.pt \
       all 100 "" cuda:0 8051
   ```

3. **Compare to Phase 1 Original**:
   - Phase 1 Original: 0% on ARC
   - Phase 1 Revised: Should be > 0%
   - **Key test**: Did unified curriculum fix the problem?

4. **Wait for Phase 2** to complete grokking, then compare:
   - Phase 1 Revised (convergence): Baseline performance
   - Phase 2 (grokking): Should exceed Phase 1 Revised
   - **Key question**: Does extended training (grokking) beat simple convergence?

## Files Structure

```
phase1_unified_convergence/
├── README.md                    # This file
├── code/
│   ├── train_convergence.py     # Main training script
│   └── curriculum_dataloader.py # Symlink to Phase 2's dataloader
├── data/
│   └── DATA_SOURCES.md          # Dataset documentation
├── runs/
│   └── convergence_YYYYMMDD_HHMMSS/
│       ├── README.md            # Auto-generated run documentation
│       ├── config.json          # Training configuration
│       ├── metrics.jsonl        # Real-time metrics
│       └── checkpoints/
│           ├── checkpoint_iter_500.pt
│           ├── checkpoint_iter_1000.pt
│           └── checkpoint_final.pt  # Final converged model
└── launch_with_dashboard.sh     # One-command launch
```

## Key Differences from Phase 2

| Aspect | Phase 1 Revised | Phase 2 Grokking |
|--------|----------------|------------------|
| **Stop condition** | Convergence (1-2 days) | Grokking (7-10 days) |
| **Goal** | Quick baseline | Extended training |
| **GPU** | cuda:0 | cuda:1 |
| **Detection** | Plateau, asymptote | 5 grokking criteria |
| **Expected accuracy** | 5-20% | 20-40%+ (if grokking works) |

## Notes

- **Reuses Phase 2 infrastructure**: Same dataloader, same curriculum, same architecture
- **Only difference**: Stops at convergence instead of waiting for grokking
- **Fair comparison**: Both trained on identical data distribution
- **Quick turnaround**: 1-2 days vs 7-10 days
- **Practical value**: Tests if unified curriculum alone (without grokking) is sufficient

This gives us the answer to: **"How much does extended training (grokking) actually help?"**
