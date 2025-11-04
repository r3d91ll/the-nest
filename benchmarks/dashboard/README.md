# Benchmark Live Monitoring Dashboard

Real-time web dashboard for monitoring BDH model benchmark evaluations.

## Features

- **Real-time metrics**: Watch accuracy, progress, and predictions as benchmark runs
- **Visual analytics**: Charts for accuracy progression, per-benchmark breakdown, system resources
- **Auto-refresh**: Updates every 5 seconds without manual reload
- **Persistent**: Dashboard stays open after benchmark completes for analysis
- **Lightweight**: Reads metrics from JSONL file, no database required

## Quick Start

**Easiest way:** Use the launch scripts in parent directory:

```bash
cd /home/todd/olympus/models/BDH

# Baseline benchmark with dashboard
./benchmarks/launch_baseline_benchmark.sh \
    experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt \
    all \
    100 \
    cuda:0 \
    8050

# Reward-based benchmark with dashboard
./benchmarks/launch_reward_benchmark.sh \
    experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt \
    all \
    100 \
    50 \
    cuda:0 \
    8051
```

Dashboard opens at `http://localhost:8050` (or specified port)

## Manual Usage

If you want to run dashboard separately:

```bash
# Start dashboard (in background)
python benchmarks/dashboard/live_monitor_benchmark.py \
    --results benchmarks/results/baseline_20251102_160000 \
    --port 8050 &

# Run benchmark (in foreground)
python benchmarks/scripts/run_baseline.py \
    --checkpoint path/to/checkpoint.pt \
    --benchmark all \
    --output benchmarks/results/baseline_20251102_160000
```

## Dashboard Components

### Overall Stats Cards
- Problems completed
- Correct count (green)
- Running accuracy (blue)
- Average time per problem (orange)

### Charts

**Accuracy Over Time**
- Line chart showing cumulative accuracy
- X-axis: Problems completed
- Y-axis: Accuracy percentage

**Benchmark Breakdown**
- Bar chart per benchmark type (ARC, GSM8K, MATH)
- Shows accuracy for each
- Displays correct/total as text

**System Metrics**
- CPU usage gauge (0-100%)
- RAM usage gauge (0-100%)

**Recent Results**
- Scrollable list of last 10 results
- ✓ (green) for correct, ✗ (red) for incorrect
- Shows benchmark type, time, problem ID

## Data Format

Dashboard reads from `metrics.jsonl` (one JSON object per line):

```json
{"id": "gsm8k_0", "type": "gsm8k", "correct": true, "inference_time": 2.3, "timestamp": 1699000000.0, "index": 0, "cumulative_accuracy": 1.0}
{"id": "gsm8k_1", "type": "gsm8k", "correct": false, "inference_time": 1.8, "timestamp": 1699000002.3, "index": 1, "cumulative_accuracy": 0.5}
```

**Required fields:**
- `id`: Problem identifier
- `type`: Benchmark type (arc, gsm8k, math)
- `correct`: Boolean, was answer correct?
- `inference_time`: Seconds to generate answer
- `cumulative_accuracy`: Running accuracy (0.0-1.0)

**Optional fields:**
- `timestamp`: Unix timestamp
- `index`: Problem index
- `baseline_correct`: For reward-based benchmarks
- `reward_correct`: For reward-based benchmarks
- `improved`: Did reward learning improve result?

## Architecture

- **Framework**: Dash + Plotly
- **Update interval**: 5 seconds
- **Data loading**: Incremental (only reads new lines from JSONL)
- **File watching**: Uses file position tracking (no inotify required)

## Dependencies

```python
dash>=2.14.0
plotly>=5.17.0
psutil>=5.9.0
```

Install via:
```bash
cd /home/todd/olympus/models/BDH
source venv/bin/activate
pip install dash plotly psutil
```

## Troubleshooting

### Dashboard not loading
- Check process: `ps aux | grep live_monitor_benchmark`
- Check logs: `tail -f benchmarks/results/*_dashboard.log`
- Check port not in use: `lsof -i :8050`

### No data showing
- Wait up to 5 minutes for `metrics.jsonl` creation
- Verify benchmark is running: `ps aux | grep run_baseline`
- Check metrics file exists: `ls benchmarks/results/*/metrics.jsonl`

### Port already in use
Change port in launch script (last argument) or manually:
```bash
python benchmarks/dashboard/live_monitor_benchmark.py --results DIR --port 8055
```

### Dashboard shows old data
Dashboard uses incremental loading. If restarting benchmark with same results directory:
1. Delete old `metrics.jsonl` file, or
2. Use new results directory with timestamp

## Stopping Dashboard

```bash
# Dashboard prints PID on startup
kill <PID>

# Or find and kill
ps aux | grep live_monitor_benchmark
kill <PID>
```

## Future Enhancements

Potential additions:
- [ ] Learning curve visualization (for reward-based benchmarks)
- [ ] Export dashboard as static HTML
- [ ] Comparison view (multiple runs side-by-side)
- [ ] Per-problem prediction display
- [ ] GPU memory usage tracking
- [ ] Pause/resume controls
- [ ] Download results as CSV
- [ ] Real-time logs viewer

## Files

```
benchmarks/dashboard/
├── README.md                        # This file
├── live_monitor_benchmark.py        # Main dashboard application
└── components/                       # (Reserved for future modular components)
```
