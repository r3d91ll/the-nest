# BDH Benchmark Live Monitoring System

**Status**: ✅ Complete and ready to use

## Overview

All BDH benchmark evaluations now support **real-time web dashboards** for monitoring progress, accuracy, and system metrics during evaluation runs.

## What's New

### 1. Live Monitoring Dashboard
- **Real-time web UI** at `http://localhost:8050` (configurable port)
- **Auto-refreshing charts** (5-second intervals)
- **Visual analytics**: Accuracy curves, benchmark breakdowns, system resources
- **Persists after completion** for final analysis

### 2. Launch Scripts
Easy one-command benchmark runs with dashboard:

```bash
# Baseline benchmark
./benchmarks/launch_baseline_benchmark.sh CHECKPOINT BENCHMARK MAX_SAMPLES DEVICE PORT

# Reward-based benchmark
./benchmarks/launch_reward_benchmark.sh CHECKPOINT BENCHMARK REWARD_ITERS MAX_SAMPLES DEVICE PORT
```

### 3. Real-Time Metrics Logging
- Benchmark scripts log to `metrics.jsonl` as they run
- Dashboard reads incrementally (no full file reload)
- Low overhead, suitable for long-running evaluations

## Quick Start

### Run Full Baseline Benchmark on Phase 1 Model

```bash
cd /home/todd/olympus/models/BDH

./benchmarks/launch_baseline_benchmark.sh \
    experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt \
    all \
    "" \
    cuda:0 \
    8050
```

**Dashboard URL**: `http://localhost:8050`

### Run Quick Test (100 samples)

```bash
./benchmarks/launch_baseline_benchmark.sh \
    experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt \
    all \
    100 \
    cuda:0 \
    8050
```

### Run Reward-Based Benchmark

```bash
./benchmarks/launch_reward_benchmark.sh \
    experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt \
    all \
    100 \
    50 \
    cuda:0 \
    8051
```

**Dashboard URL**: `http://localhost:8051`

## Dashboard Features

### Metrics Displayed

**Overall Stats (4 cards)**
1. Problems completed (total count)
2. Correct answers (green, with count)
3. Running accuracy (blue, percentage)
4. Average time per problem (orange, seconds)

**Charts**

1. **Accuracy Over Time**
   - Line chart showing cumulative accuracy
   - Watch model performance evolve

2. **Benchmark Breakdown**
   - Bar chart per benchmark (ARC, GSM8K, MATH)
   - Shows per-benchmark accuracy
   - Displays correct/total counts

3. **System Resources**
   - CPU usage gauge (0-100%)
   - RAM usage gauge (0-100%)
   - Monitor system load during evaluation

4. **Recent Results**
   - Scrollable list of last 10 problems
   - ✓ (green) for correct, ✗ (red) for incorrect
   - Shows benchmark type, time, problem ID

### Auto-Refresh
Dashboard updates every 5 seconds automatically (no manual refresh needed)

## File Structure

```
benchmarks/
├── launch_baseline_benchmark.sh         # Launch baseline with dashboard
├── launch_reward_benchmark.sh           # Launch reward-based with dashboard
├── USAGE.md                             # Updated usage guide
├── LIVE_MONITORING_SETUP.md             # This file
│
├── scripts/
│   ├── run_baseline.py                  # Baseline evaluation (now logs metrics.jsonl)
│   ├── run_with_rewards.py              # Reward-based evaluation (now logs metrics.jsonl)
│   └── compare_results.py               # Compare baseline vs reward results
│
├── dashboard/
│   ├── README.md                        # Dashboard documentation
│   └── live_monitor_benchmark.py        # Dashboard application
│
└── results/
    ├── baseline_YYYYMMDD_HHMMSS/
    │   ├── metrics.jsonl                # Real-time metrics (for dashboard)
    │   ├── summary.json                 # Final aggregate metrics
    │   └── results.json                 # Full per-problem results
    │
    ├── baseline_YYYYMMDD_HHMMSS_dashboard.log
    │
    ├── reward_YYYYMMDD_HHMMSS/
    │   ├── metrics.jsonl
    │   ├── summary.json
    │   └── results.json
    │
    └── reward_YYYYMMDD_HHMMSS_dashboard.log
```

## Launch Script Arguments

### `launch_baseline_benchmark.sh`

```bash
./benchmarks/launch_baseline_benchmark.sh [checkpoint] [benchmark] [max_samples] [device] [port]
```

**Arguments:**
1. `checkpoint`: Path to model checkpoint (`.pt` file)
2. `benchmark`: Which benchmark to run (`arc`, `gsm8k`, `math`, or `all`)
3. `max_samples`: Maximum samples to evaluate (empty `""` = all samples)
4. `device`: Device to use (`cuda:0`, `cuda:1`, `cpu`)
5. `port`: Dashboard port (default: `8050`)

**Example:**
```bash
./benchmarks/launch_baseline_benchmark.sh \
    experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt \
    all \
    100 \
    cuda:0 \
    8050
```

### `launch_reward_benchmark.sh`

```bash
./benchmarks/launch_reward_benchmark.sh [checkpoint] [benchmark] [reward_iters] [max_samples] [device] [port]
```

**Arguments:**
1. `checkpoint`: Path to model checkpoint
2. `benchmark`: Which benchmark to run
3. `reward_iters`: Number of reward iterations per problem (default: `100`)
4. `max_samples`: Maximum samples (empty `""` = all)
5. `device`: Device to use
6. `port`: Dashboard port (default: `8051`)

**Example:**
```bash
./benchmarks/launch_reward_benchmark.sh \
    experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt \
    all \
    100 \
    50 \
    cuda:0 \
    8051
```

## What the Launch Scripts Do

1. **Validate** checkpoint exists
2. **Activate** virtual environment (if present)
3. **Start dashboard** in background
   - Logs to `${RESULTS_DIR}_dashboard.log`
   - Prints PID and URL
4. **Run benchmark** in foreground
   - Shows real-time progress
   - Logs metrics to `metrics.jsonl`
5. **Keep dashboard running** after completion
   - User can continue viewing results
   - Kill manually when done: `kill <DASHBOARD_PID>`

## Typical Workflow

### Quick Test Run

```bash
# 1. Run quick baseline (100 samples, ~5-10 minutes)
./benchmarks/launch_baseline_benchmark.sh \
    experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt \
    all \
    100 \
    cuda:0 \
    8050

# 2. Open browser to http://localhost:8050

# 3. Watch real-time progress

# 4. When complete, review final results in dashboard

# 5. Stop dashboard
kill <DASHBOARD_PID>  # Printed during launch
```

### Full Publication Run

```bash
# 1. Run full baseline (all samples, ~3-8 hours)
./benchmarks/launch_baseline_benchmark.sh \
    experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt \
    all \
    "" \
    cuda:0 \
    8050

# 2. Monitor progress at http://localhost:8050

# 3. Run full reward-based (all samples, ~30-80 hours)
./benchmarks/launch_reward_benchmark.sh \
    experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt \
    all \
    100 \
    "" \
    cuda:0 \
    8051

# 4. Monitor at http://localhost:8051

# 5. Compare results
python benchmarks/scripts/compare_results.py \
    benchmarks/results/baseline_YYYYMMDD_HHMMSS \
    benchmarks/results/reward_YYYYMMDD_HHMMSS
```

## Estimated Runtimes

### Quick Test (100 samples per benchmark)
- **Baseline**: 5-15 minutes
- **Reward-based** (100 iters/problem): 50-150 minutes

### Full Benchmark (all samples)
- **ARC**: ~400 problems × 2-5s = 13-33 minutes
- **GSM8K**: ~1,319 problems × 2-5s = 44-110 minutes
- **MATH**: ~5,000 problems × 2-5s = 167-417 minutes
- **Total Baseline**: 3-8 hours
- **Total Reward-based**: 30-80 hours

**Recommendation**: Always start with quick test (100 samples) to verify everything works before committing to full run.

## Troubleshooting

### Dashboard not loading
```bash
# Check if running
ps aux | grep live_monitor_benchmark

# Check logs
tail -f benchmarks/results/*_dashboard.log

# Check port
lsof -i :8050
```

### No data in dashboard
- Wait up to 5 minutes for `metrics.jsonl` creation
- Verify benchmark is running: `ps aux | grep run_baseline`
- Check file exists: `ls benchmarks/results/*/metrics.jsonl`

### Port already in use
Change port (last argument):
```bash
./benchmarks/launch_baseline_benchmark.sh ... 8055
```

### Want to stop dashboard early
```bash
kill <DASHBOARD_PID>  # Printed during launch

# Or find it
ps aux | grep live_monitor_benchmark
kill <PID>
```

## Manual Mode (Without Dashboard)

If you prefer command-line only:

```bash
# Baseline
python benchmarks/scripts/run_baseline.py \
    --checkpoint path/to/checkpoint.pt \
    --benchmark all \
    --device cuda:0 \
    --output benchmarks/results/baseline_manual

# Reward-based
python benchmarks/scripts/run_with_rewards.py \
    --checkpoint path/to/checkpoint.pt \
    --benchmark all \
    --reward-iterations 100 \
    --device cuda:0 \
    --output benchmarks/results/reward_manual
```

Metrics will still be logged to `metrics.jsonl`, but dashboard won't be running.

## Dependencies

Dashboard requires:
```bash
pip install dash plotly psutil
```

Already included if using BDH virtual environment.

## Next Steps

### Phase 1 Benchmarking
1. Run quick test to verify setup:
   ```bash
   ./benchmarks/launch_baseline_benchmark.sh \
       experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt \
       all 100 cuda:0 8050
   ```

2. If successful, run full baseline

3. Run reward-based evaluation

4. Compare results

### Phase 2 Benchmarking (After Grokking)
Same workflow but with Phase 2 checkpoint:
```bash
./benchmarks/launch_baseline_benchmark.sh \
    experiments/phase2_grokking_study/runs/grokking_YYYYMMDD/checkpoint_grokking_detected.pt \
    all "" cuda:1 8051
```

## Summary

✅ **Live monitoring dashboards** for all benchmarks
✅ **One-command launches** via shell scripts
✅ **Real-time metrics logging** to JSONL
✅ **Comprehensive documentation** in USAGE.md
✅ **Troubleshooting guides** for common issues
✅ **Flexible deployment** (with or without dashboard)

**Ready to benchmark Phase 1 model now!**
