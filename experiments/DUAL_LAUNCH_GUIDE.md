# Dual Experiment Launch Guide

**Two separate experiments, one dashboard**

---

## Quick Start

### 1. Launch Both Experiments (Parallel)

**Terminal 1** - Spiral (GPU 0):
```bash
cd /home/todd/olympus/models/BDH/experiments/hierarchical_spiral
./launch.sh
```

**Terminal 2** - Random (GPU 1):
```bash
cd /home/todd/olympus/models/BDH/experiments/hierarchical_random
./launch.sh
```

### 2. Launch Dashboard (Separate Terminal)

**Terminal 3** - Unified Dashboard:
```bash
cd /home/todd/olympus/models/BDH
python -m src.utils.dashboard.app --port 8080
```

Open: **http://localhost:8080**

---

## Monitor Training

### Watch Logs

**Spiral**:
```bash
tail -f /home/todd/olympus/models/BDH/experiments/hierarchical_spiral/training.log
```

**Random**:
```bash
tail -f /home/todd/olympus/models/BDH/experiments/hierarchical_random/training.log
```

### Check GPU Usage

```bash
watch -n 2 nvidia-smi
```

Expected:
```
GPU 0: 100% (spiral)    ~12GB memory
GPU 1: 100% (random)    ~12GB memory
```

### Check Running Processes

```bash
ps aux | grep train.py
```

---

## Stop Experiments

### Find PIDs

```bash
ps aux | grep train.py
```

### Kill Specific Experiment

```bash
kill <PID>
```

### Kill All Training

```bash
pkill -f "train.py"
```

### Kill Dashboard

```bash
pkill -f "dashboard.app"
```

---

## Experiment Structure

```
experiments/
├── hierarchical_spiral/          # GPU 0 - Fixed geometry
│   ├── README.md
│   ├── launch.sh                # Training only
│   ├── train.py
│   ├── phase3_dataset.py
│   ├── iteration_order.json     # Same order as random
│   ├── data/                    # Symlink to corpus
│   ├── training.log
│   └── runs/
│       └── run_YYYYMMDD_HHMMSS/
│           ├── metrics.jsonl    # Dashboard reads this
│           ├── config.json
│           └── checkpoints/
│
├── hierarchical_random/          # GPU 1 - Dynamic top-k
│   ├── README.md
│   ├── launch.sh                # Training only
│   ├── train.py
│   ├── phase3_dataset.py
│   ├── iteration_order.json     # Same order as spiral
│   ├── data/                    # Symlink to corpus
│   ├── training.log
│   └── runs/
│       └── run_YYYYMMDD_HHMMSS/
│           ├── metrics.jsonl    # Dashboard reads this
│           ├── config.json
│           └── checkpoints/
│
└── DUAL_LAUNCH_GUIDE.md          # This file
```

---

## Key Features

### Experiments Are Separate
- ✅ Each experiment is its own directory
- ✅ Each has its own `runs/` for outputs
- ✅ Dashboard sees them as separate experiments
- ✅ Can work on dashboard independently of training

### Training Is Independent
- ✅ Experiments launch separately (no coupling)
- ✅ Training logs to `training.log` in each directory
- ✅ Metrics logged to `runs/TIMESTAMP/metrics.jsonl`
- ✅ Can restart one experiment without affecting the other

### Dashboard Is Independent
- ✅ Dashboard runs separately from training
- ✅ Can restart dashboard without stopping training
- ✅ Can work on dashboard code while experiments run
- ✅ Auto-discovers both experiments via directory structure

---

## Controlled Comparison

**Both experiments are IDENTICAL except for Layer 0 strategy**:

| Feature | Spiral | Random |
|---------|--------|--------|
| **Dataset** | PostgreSQL (10k iterations) | Same |
| **Iteration Order** | `iteration_order.json` (seed=42) | **Same** |
| **Batch Size** | 8 | Same |
| **Learning Rate** | 3e-4 | Same |
| **Max Iterations** | 100,000 | Same |
| **Model Architecture** | 6L × 256D × 4H (25M params) | Same |
| **Auto-Stop** | 90% convergence | Same |
| **Layer 0 Strategy** | Fixed geometry | **Top-k dynamic** |

**Only difference**: How Layer 0 selects its 256 neurons

---

## Expected Timeline

- **Auto-stop**: Both stop when reaching 90% convergence
- **Estimated time**: 5-10 hours (depends on convergence speed)
- **Checkpoints**: Every 5,000 iterations (~50 minutes)
- **May finish early**: If convergence reaches 90% before max iterations

---

## Troubleshooting

### Experiment not appearing in dashboard
- Wait 60 seconds after training starts
- Check that `metrics.jsonl` exists in `runs/TIMESTAMP/`
- Refresh dashboard page
- Check dashboard can find experiment directory

### GPU not used
```bash
nvidia-smi  # Verify correct GPU is active
ps aux | grep train.py  # Check process is running
tail -f hierarchical_spiral/training.log  # Check for errors
```

### Dashboard shows wrong experiment
- This is fixed! Experiments are now separate directories
- Dashboard should see both `hierarchical_spiral` and `hierarchical_random`

### OOM errors
Both experiments use batch size 8 (tested to fit in 44GB GPU)

---

## Analysis After Completion

**Compare**:
- Which converged first (iterations to 90%)?
- Which achieved lower final loss?
- Which had smoother loss trajectory?
- Convergence speed differences?

**Interpretation**:
- **If Spiral wins**: Fixed geometry provides learning benefits
- **If Random wins**: Dynamic adaptation optimizes better
- **If equivalent**: Constraint matters more than strategy

---

## Related Documentation

- **Spiral Experiment**: `hierarchical_spiral/README.md`
- **Random Experiment**: `hierarchical_random/README.md`
- **Phase 3 Overview**: `phase3_hierarchical_curriculum/README.md`
- **Auto-Stop Feature**: `phase3_hierarchical_curriculum/AUTO_STOP_CONVERGENCE.md`

---

**Status**: ✅ Ready to launch
**Dashboard Port**: 8080
**GPU Allocation**: GPU 0 (spiral), GPU 1 (random)
