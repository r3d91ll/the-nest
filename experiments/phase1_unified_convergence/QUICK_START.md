# Quick Start - Phase 1 Revised

**Status**: ✅ Ready to launch
**GPU**: cuda:0
**Expected Duration**: 1-2 days

## What This Is

A **corrected** Phase 1 that uses the same unified curriculum approach as Phase 2, but stops at convergence instead of waiting for grokking.

**Purpose**:
- Fix the catastrophic failure of original Phase 1 (0% on ARC)
- Provide baseline for comparing against Phase 2 grokking
- Test if unified curriculum alone (without grokking) is sufficient

## Launch Training

### One-Command Launch (Recommended)

```bash
cd /home/todd/olympus/models/BDH/experiments/phase1_unified_convergence
./launch_with_dashboard.sh
```

**Dashboard**: `http://localhost:8050`

### Manual Launch (Without Dashboard)

```bash
cd /home/todd/olympus/models/BDH/experiments/phase1_unified_convergence/code
python train_convergence.py
```

## What It Does

1. **Loads unified curriculum**: All 6 levels simultaneously (like Phase 2)
2. **Uniform sampling**: Equal weights throughout training (no shifting)
3. **Trains to convergence**: Stops when loss plateaus (~1-2 days)
4. **Saves checkpoint**: Final converged model for benchmarking

## Convergence Criteria

Training stops when **ANY** of:
- Loss plateau: < 1% change over 500 iterations
- Asymptote: Reached 95% of estimated asymptotic loss
- Safety: 50,000 iterations maximum

## After Convergence

Once training stops:

### 1. Benchmark (Baseline)
```bash
cd /home/todd/olympus/models/BDH
./benchmarks/launch_baseline_benchmark.sh \
    experiments/phase1_unified_convergence/runs/convergence_YYYYMMDD_HHMMSS/checkpoints/checkpoint_final.pt \
    all \
    "" \
    cuda:0 \
    8050
```

### 2. Benchmark (With Rewards)
```bash
./benchmarks/launch_reward_benchmark.sh \
    experiments/phase1_unified_convergence/runs/convergence_YYYYMMDD_HHMMSS/checkpoints/checkpoint_final.pt \
    all \
    100 \
    "" \
    cuda:0 \
    8051
```

### 3. Compare Results
```bash
python benchmarks/scripts/compare_results.py \
    benchmarks/results/baseline_YYYYMMDD_HHMMSS \
    benchmarks/results/reward_YYYYMMDD_HHMMSS
```

## Expected Results

**Phase 1 Original** (failed):
- ARC: 0%
- GSM8K: ~0%
- MATH: ~0%

**Phase 1 Revised** (this experiment):
- ARC: 5-20% (much better!)
- GSM8K: 10-30%
- MATH: 5-15%

**Phase 2 Grokked** (hypothesis):
- ARC: 20-40%+ (if grokking works)
- GSM8K: 30-50%+
- MATH: 15-30%+

## Monitoring

**Dashboard** (`http://localhost:8050`):
- Real-time loss curves
- Convergence detection status
- System metrics (GPU, RAM)

**Logs**:
- Training: stdout
- Dashboard: `runs/convergence_YYYYMMDD_HHMMSS_dashboard.log`
- Metrics: `runs/convergence_YYYYMMDD_HHMMSS/metrics.jsonl`

## Files

```
phase1_unified_convergence/
├── README.md                    # Full experimental design
├── QUICK_START.md               # This file
├── launch_with_dashboard.sh     # One-command launch
├── code/
│   ├── train_convergence.py     # Training script
│   └── curriculum_dataloader.py # Symlink to Phase 2's dataloader
├── data/
│   └── DATA_SOURCES.md          # Dataset info
└── runs/
    └── convergence_YYYYMMDD/    # Training outputs
        ├── config.json
        ├── metrics.jsonl
        ├── README.md
        └── checkpoints/
            └── checkpoint_final.pt
```

## Key Differences from Phase 2

| Aspect | Phase 1 Revised | Phase 2 Grokking |
|--------|----------------|------------------|
| **Stop condition** | Convergence | Grokking (5 criteria) |
| **Duration** | 1-2 days | 7-10 days |
| **GPU** | cuda:0 | cuda:1 |
| **Goal** | Quick baseline | Extended training test |
| **Expected accuracy** | 5-20% | 20-40%+ (if grokking works) |

## Troubleshooting

### Out of Memory
- Batch size already at minimum (1)
- Check no other processes on GPU 0
- Try: `nvidia-smi` to see GPU usage

### Dashboard Not Loading
```bash
# Check if running
ps aux | grep live_monitor

# Check logs
tail -f runs/convergence_*/runs/*_dashboard.log
```

### Want to Resume After Crash
```bash
cd code
python train_convergence.py --resume ../runs/convergence_YYYYMMDD/checkpoints/checkpoint_iter_XXXX.pt
```

## Timeline

- **Now**: Launch training
- **Day 1-2**: Training to convergence
- **Day 2**: Benchmark converged model
- **Day 3+**: Wait for Phase 2 to complete, then compare

While Phase 1 finishes in 1-2 days, Phase 2 continues for 7-10 days total. This gives us baseline results quickly while Phase 2 grokking continues.
