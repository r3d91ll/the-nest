# Phase 2: Grokking Study

## Experiment Overview

**Experiment ID**: `unknown`
**Started**: November 02, 2025
**Status**: Training Started

## Hypothesis

Extended training with uniform curriculum sampling induces grokking - a phase transition from memorization to true cross-modal reasoning

## Architectural Design

### Model Specifications
- **Vocabulary Size**: 256

### Training Configuration

## Architecture Notes


### Model Architecture
- **Parameters**: 403,177,472 (403M)
- **Layers**: 16
- **Embedding Dimension**: 1024
- **Attention Heads**: 16

### Training Approach
- **Unified Dataset**: All 6 curriculum levels loaded simultaneously
- **Sampling**: Uniform weights throughout training: [0.17, 0.17, 0.17, 0.17, 0.16, 0.16]
- **Key Principle**: Consistent data distribution (no moving target)
- **Convergence**: Measured on ENTIRE unified dataset, not per-level

### Grokking Detection
Model will automatically stop when ≥3 of 5 criteria met:
1. **Generalization Gap Collapse**: val_loss - train_loss < 0.05
2. **Plateau → Drop**: Val loss plateaus, then drops >30%
3. **Sustained Improvement**: Negative slope with R² > 0.5
4. **Cross-Modal Transfer**: L3 metrics improve across all modalities
5. **Statistical Stability**: Coefficient of variation < 0.02

### Expected Duration
7-10 days continuous training (with early stopping if grokking detected)

### Dashboard Monitoring
Launch dashboard to monitor grokking metrics:

```bash
cd /home/todd/olympus/models/BDH
python -m src.utils.dashboard.live_monitor \
    --experiment phase2_grokking_study/runs/grokking_20251102_154851 \
    --port 8051
```

Then visit: http://localhost:8051

The dashboard includes:
- **Grokking Metrics Tab**: Real-time visualization of 5 criteria
- **Grokking Score**: X/5 banner with color-coded status
- **Auto-alert**: Notification when score ≥ 3 (grokking detected)


## Monitoring & Visualization

### Logs
- **Training Log**: `../../training.log`
- **Dashboard Log**: `../../dashboard.log`
- **Metrics**: `metrics.jsonl` (JSONL format)


## Files in This Run

- `README.md` - This file
- `config.json` - Complete experiment configuration
- `metrics.jsonl` - Training metrics (loss, GPU, convergence)

