# Benchmark Runner Scripts

Scripts for evaluating BDH models on standardized benchmarks.

## Overview

Two evaluation modes:
1. **Baseline**: Zero-shot evaluation, no learning
2. **With Rewards**: Evaluate with reward-based learning signals

## Scripts

### `run_baseline.py`
Evaluate model performance without any reward signals.

**Usage:**
```bash
python run_baseline.py \
    --checkpoint /path/to/checkpoint.pt \
    --benchmark all \
    --output results/baseline_YYYYMMDD
```

**Arguments:**
- `--checkpoint`: Path to model checkpoint (.pt file)
- `--benchmark`: Which benchmark to run (`arc`, `gsm8k`, `math`, or `all`)
- `--output`: Output directory for results
- `--max-samples`: Limit number of test samples (default: all)
- `--device`: Device to use (`cuda:0`, `cuda:1`, `cpu`)

**Outputs:**
- `results.json`: Per-problem results
- `summary.json`: Overall accuracy metrics
- `predictions.txt`: Model predictions for inspection

### `run_with_rewards.py`
Evaluate model with reward signals for correct/incorrect answers.

**Usage:**
```bash
python run_with_rewards.py \
    --checkpoint /path/to/checkpoint.pt \
    --benchmark all \
    --reward-iterations 100 \
    --output results/reward_YYYYMMDD
```

**Arguments:**
- Same as baseline, plus:
- `--reward-iterations`: Number of reward updates per problem
- `--learning-rate`: Learning rate for reward updates (default: 1e-4)
- `--reward-scale`: Scale of reward signal (default: 1.0)

**Outputs:**
- `results.json`: Per-problem results with learning curves
- `summary.json`: Accuracy before/after rewards
- `learning_curves.png`: Visualization of improvement

## Comparison

Run both modes and compare:
```bash
# 1. Run baseline
python run_baseline.py --checkpoint model.pt --benchmark all --output results/baseline

# 2. Run with rewards
python run_with_rewards.py --checkpoint model.pt --benchmark all --output results/reward

# 3. Compare
python compare_results.py results/baseline results/reward
```

## Expected Behavior

**Hypothesis**: Model trained with Liberal Education curriculum should show:
- **Baseline**: Reasonable zero-shot performance on math/reasoning tasks
- **With Rewards**: Ability to improve through reward signals (demonstrating plasticity)
- **Delta**: Positive learning delta shows post-training adaptability

**Key Metrics**:
- Accuracy improvement: `reward_acc - baseline_acc`
- Learning rate: How quickly accuracy improves with rewards
- Retention: Does improvement persist across problems?

## Implementation Notes

### Reward Signal Design
```python
# Correct answer
reward = +1.0 * reward_scale

# Incorrect answer
reward = -0.5 * reward_scale
```

### Gradient Updates
Uses standard backprop with frozen base weights, only updating task-specific adapter layers (if present) or fine-tuning last N layers.

### Metrics Tracked
- Pre-reward accuracy
- Post-reward accuracy
- Per-iteration accuracy (learning curve)
- Time per problem
- GPU memory usage
