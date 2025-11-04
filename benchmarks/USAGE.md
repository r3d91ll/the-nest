# Benchmark Usage Guide

Quick guide for running benchmarks on BDH models with **live monitoring dashboards**.

## Quick Start (WITH LIVE MONITORING - RECOMMENDED)

### 1. Run Baseline Evaluation with Dashboard

Test zero-shot performance with real-time monitoring:

```bash
cd /home/todd/olympus/models/BDH

# Phase 1 Liberal Education model - Full benchmark
./benchmarks/launch_baseline_benchmark.sh \
    experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt \
    all \
    "" \
    cuda:0 \
    8050

# Phase 1 - Quick test (100 samples)
./benchmarks/launch_baseline_benchmark.sh \
    experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt \
    all \
    100 \
    cuda:0 \
    8050

# Phase 2 Grokked model - Full benchmark (when ready)
./benchmarks/launch_baseline_benchmark.sh \
    experiments/phase2_grokking_study/runs/grokking_YYYYMMDD/checkpoint_grokking_detected.pt \
    all \
    "" \
    cuda:1 \
    8051
```

**Dashboard will open at:** `http://localhost:8050`

- Shows real-time accuracy progression
- Per-benchmark breakdown
- System resource usage
- Recent predictions with ✓/✗ indicators

### 2. Run Reward-Based Evaluation with Dashboard

Test post-training learning ability with real-time monitoring:

```bash
# Phase 1 model with rewards - Full benchmark
./benchmarks/launch_reward_benchmark.sh \
    experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt \
    all \
    100 \
    "" \
    cuda:0 \
    8051

# Phase 1 - Quick test (50 samples)
./benchmarks/launch_reward_benchmark.sh \
    experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt \
    all \
    100 \
    50 \
    cuda:0 \
    8051

# Phase 2 grokked model with rewards - Full benchmark (when ready)
./benchmarks/launch_reward_benchmark.sh \
    experiments/phase2_grokking_study/runs/grokking_YYYYMMDD/checkpoint_grokking_detected.pt \
    all \
    100 \
    "" \
    cuda:1 \
    8052
```

**Dashboard will open at:** `http://localhost:8051`

- Shows baseline vs reward-based accuracy in real-time
- Tracks improvement delta
- Displays learning curves
- System resource monitoring

### 3. Compare Results

```bash
python benchmarks/scripts/compare_results.py \
    benchmarks/results/baseline_20251102_160000 \
    benchmarks/results/reward_20251102_163000
```

## Live Dashboard Features

When using the launch scripts, a web dashboard automatically opens showing:

### Real-Time Metrics
- **Overall Stats**: Problems completed, correct count, running accuracy, avg time per problem
- **Accuracy Curve**: Watch accuracy evolve as more problems are evaluated
- **Per-Benchmark Breakdown**: See how model performs on ARC vs GSM8K vs MATH
- **System Resources**: CPU and RAM usage monitoring

### Viewing the Dashboard
1. Launch benchmark using `launch_baseline_benchmark.sh` or `launch_reward_benchmark.sh`
2. Open browser to `http://localhost:8050` (or specified port)
3. Dashboard auto-refreshes every 5 seconds
4. View results in real-time as benchmark runs
5. Dashboard stays open after benchmark completes for final analysis

### Stopping the Dashboard
```bash
# Dashboard prints its PID on startup
kill <DASHBOARD_PID>

# Or find and kill manually
ps aux | grep live_monitor_benchmark
kill <PID>
```

## Manual Benchmark Runs (Without Dashboard)

If you prefer command-line only without the dashboard:

### ARC-AGI Only

```bash
python benchmarks/scripts/run_baseline.py \
    --checkpoint path/to/checkpoint.pt \
    --benchmark arc \
    --max-samples 100
```

### GSM8K Only

```bash
python benchmarks/scripts/run_baseline.py \
    --checkpoint path/to/checkpoint.pt \
    --benchmark gsm8k \
    --max-samples 100
```

### MATH Only

```bash
python benchmarks/scripts/run_baseline.py \
    --checkpoint path/to/checkpoint.pt \
    --benchmark math \
    --max-samples 100
```

## Full Benchmark Suite (Publication-Ready)

For complete evaluation on full datasets with live monitoring:

```bash
# Baseline - All benchmarks, all problems (may take hours)
./benchmarks/launch_baseline_benchmark.sh \
    experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt \
    all \
    "" \
    cuda:0 \
    8050

# With rewards - All benchmarks, all problems (will take even longer)
./benchmarks/launch_reward_benchmark.sh \
    experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt \
    all \
    100 \
    "" \
    cuda:0 \
    8051

# Compare results
python benchmarks/scripts/compare_results.py \
    benchmarks/results/baseline_YYYYMMDD_HHMMSS \
    benchmarks/results/reward_YYYYMMDD_HHMMSS
```

**Estimated Runtime:**
- **ARC**: ~400 problems × 2-5s = 13-33 minutes
- **GSM8K**: ~1,319 problems × 2-5s = 44-110 minutes
- **MATH**: ~5,000 problems × 2-5s = 167-417 minutes (2.8-6.9 hours)
- **Total Baseline**: ~3-8 hours
- **Total with Rewards** (100 iterations per problem): ~30-80 hours

**Recommendation**: Start with `--max-samples 100` for each benchmark (5-15 minutes total) to verify everything works before running full suite.

## Understanding Results

### Baseline Results

**Expected for Phase 1 model:**
- GSM8K: ~10-30% (grade school math)
- MATH: ~5-15% (competition math is very hard)
- ARC: ~5-20% (visual reasoning)

These are zero-shot without fine-tuning. Liberal education curriculum provides broad foundation but not specialized training.

### Reward-Based Results

**Key metric: Improvement**

Positive improvement indicates:
- ✅ Model retains plasticity after training
- ✅ Can learn from reward signals
- ✅ Not overfitted/frozen

**Interpretation:**
- **+5-10% improvement**: Strong post-training learning
- **+1-5% improvement**: Moderate learning ability
- **0-1% improvement**: Minimal plasticity
- **Negative improvement**: Possible catastrophic forgetting or reward overfitting

### Phase 1 vs Phase 2 Hypothesis

We hypothesize that Phase 2 (grokked model) will show:
1. **Higher baseline accuracy** - Better generalization from grokking
2. **Similar or better reward learning** - Grokking shouldn't reduce plasticity
3. **More stable improvements** - Better representations = more robust learning

## Advanced Options

### Adjust Learning Rate

```bash
python benchmarks/scripts/run_with_rewards.py \
    --checkpoint path/to/checkpoint.pt \
    --benchmark gsm8k \
    --reward-iterations 100 \
    --learning-rate 5e-5 \
    --max-samples 50
```

### Adjust Reward Scale

```bash
python benchmarks/scripts/run_with_rewards.py \
    --checkpoint path/to/checkpoint.pt \
    --benchmark gsm8k \
    --reward-iterations 100 \
    --reward-scale 2.0 \
    --max-samples 50
```

### Use CPU (slower but works without GPU)

```bash
python benchmarks/scripts/run_baseline.py \
    --checkpoint path/to/checkpoint.pt \
    --benchmark gsm8k \
    --device cpu \
    --max-samples 10
```

## Results Structure

```
benchmarks/results/
├── baseline_20251102_160000/
│   ├── metrics.jsonl         # Real-time metrics (for dashboard)
│   ├── summary.json          # High-level metrics
│   └── results.json          # Per-problem details
│
├── baseline_20251102_160000_dashboard.log  # Dashboard logs
│
├── reward_20251102_163000/
│   ├── metrics.jsonl         # Real-time metrics (for dashboard)
│   ├── summary.json          # Before/after metrics
│   └── results.json          # Per-problem with learning curves
│
├── reward_20251102_163000_dashboard.log    # Dashboard logs
│
└── comparison_20251102.json  # Side-by-side comparison
```

**Key Files:**
- `metrics.jsonl`: Line-by-line metrics as benchmark runs (read by dashboard)
- `summary.json`: Final aggregate metrics
- `results.json`: Full per-problem results with predictions
- `*_dashboard.log`: Dashboard stdout/stderr (check if dashboard not working)

## Troubleshooting

### Dashboard Not Loading

**Check if dashboard is running:**
```bash
ps aux | grep live_monitor_benchmark
```

**Check dashboard logs:**
```bash
tail -f benchmarks/results/baseline_YYYYMMDD_HHMMSS_dashboard.log
```

**Common fixes:**
- Port already in use: Change port in launch script (last argument)
- Browser cache: Hard refresh (Ctrl+Shift+R) or try incognito mode
- Firewall blocking: Check firewall allows localhost connections on port

### Dashboard Shows No Data

**Wait for metrics file:**
Dashboard waits up to 5 minutes for `metrics.jsonl` to be created. Check:
```bash
ls -lh benchmarks/results/baseline_YYYYMMDD_HHMMSS/metrics.jsonl
```

**If missing:**
- Benchmark may not have started yet
- Check benchmark process is running: `ps aux | grep run_baseline`
- Check for errors in benchmark stdout

### Out of Memory

Reduce batch size or use smaller samples:
```bash
--max-samples 10
```

### Slow Inference

Use CPU or reduce context:
```bash
--device cpu --max-samples 10
```

### Import Errors

Make sure you're running from BDH root:
```bash
cd /home/todd/olympus/models/BDH
./benchmarks/launch_baseline_benchmark.sh ...
```

### Port Already in Use

Change the port (last argument):
```bash
./benchmarks/launch_baseline_benchmark.sh \
    path/to/checkpoint.pt \
    all \
    100 \
    cuda:0 \
    8055  # Different port
```

## Next Steps

After running benchmarks:

1. **Analyze results** - Look at `summary.json` for overall metrics
2. **Review predictions** - Check `results.json` for per-problem analysis
3. **Compare models** - Use `compare_results.py` for Phase 1 vs Phase 2
4. **Document findings** - Add results to experiment README
