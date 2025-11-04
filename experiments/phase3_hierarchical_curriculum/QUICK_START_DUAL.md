# Quick Start: Dual Experiments

## TL;DR

```bash
cd /home/todd/olympus/models/BDH/experiments/phase3_hierarchical_curriculum
./launch_dual_experiments.sh
```

Open: **http://localhost:8080**

---

## What This Does

Launches TWO experiments simultaneously:

| Experiment | GPU | Strategy | Output |
|------------|-----|----------|--------|
| **Spiral** | GPU 0 | Fixed geometry | `runs_spiral/` |
| **Random** | GPU 1 | Top-K dynamic | `runs_random/` |

Both use **SAME iteration order** for controlled comparison.

---

## Monitoring

### Unified Dashboard
**http://localhost:8080** - Shows both experiments

### Training Logs
```bash
tail -f training_spiral.log
tail -f training_random.log
```

### GPU Usage
```bash
watch -n 2 nvidia-smi
```

Expected:
```
GPU 0: 100% (spiral)
GPU 1: 100% (random)
```

---

## Stop Experiments

PIDs are printed at launch. To stop:

```bash
kill <spiral_PID> <random_PID> <dashboard_PID>
```

Or kill all:
```bash
pkill -f "train.py"
pkill -f "dashboard.app"
```

---

## Files Generated

```
phase3_hierarchical_curriculum/
├── iteration_order.json        # Fixed order (seed=42)
├── training_spiral.log          # GPU 0 log
├── training_random.log          # GPU 1 log
├── runs_spiral/                 # GPU 0 output
│   └── run_YYYYMMDD_HHMMSS/
│       ├── metrics.jsonl
│       ├── config.json
│       └── checkpoints/
└── runs_random/                 # GPU 1 output
    └── run_YYYYMMDD_HHMMSS/
        ├── metrics.jsonl
        ├── config.json
        └── checkpoints/
```

---

## Expected Timeline

- **5-6 hours** to complete (parallel execution)
- Checkpoints every 5,000 iterations (~50 minutes)
- Auto-saves latest checkpoint continuously

---

## Troubleshooting

### Dashboard doesn't show experiments
- Wait 60 seconds after launch
- Refresh page (auto-refresh every 10 sec)
- Check dashboard log: `/tmp/unified_dashboard.log`

### GPU not used
```bash
nvidia-smi  # Check both GPUs active
ps aux | grep train.py  # Check both processes running
```

### OOM errors
Reduce batch size in `launch_dual_experiments.sh`:
```bash
BATCH_SIZE=4  # Or 2
```

---

## What Makes This Controlled

✅ **Same dataset**: Both load from same PostgreSQL database
✅ **Same order**: Both use `iteration_order.json` (seed=42)
✅ **Same hyperparams**: Batch size, LR, optimizer all identical
✅ **Only difference**: Layer 0 neuron placement strategy

This ensures: **Spiral vs Random** is the ONLY variable.

---

## Documentation

- **Full design**: `DUAL_EXPERIMENT_DESIGN.md`
- **Setup guide**: `ALBERTO.md`
- **Build summary**: `PHASE3_BUILD_COMPLETE.md`

---

**Ready to launch!** 🚀
