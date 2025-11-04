# Phase 1 Revised: Unified Curriculum to Convergence

## Experiment Overview

**Experiment ID**: `unknown`
**Started**: November 02, 2025
**Status**: Training Started

## Hypothesis

Unified curriculum training to convergence (without extended grokking) provides reasonable baseline performance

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
- **Stop Condition**: Convergence (NOT grokking)

### Convergence Detection
Training stops when ANY of these criteria met:
1. **Loss Plateau**: Val loss change < 1% over 500 iterations
2. **Asymptotic Approach**: Val loss ≤ 95% of estimated asymptote
3. **Safety Limit**: 50,000 iterations

### Expected Duration
1-2 days to convergence (much faster than Phase 2 grokking: 7-10 days)


## Monitoring & Visualization

### Logs
- **Training Log**: `../../training.log`
- **Dashboard Log**: `../../dashboard.log`
- **Metrics**: `metrics.jsonl` (JSONL format)


## Files in This Run

- `README.md` - This file
- `config.json` - Complete experiment configuration
- `metrics.jsonl` - Training metrics (loss, GPU, convergence)

