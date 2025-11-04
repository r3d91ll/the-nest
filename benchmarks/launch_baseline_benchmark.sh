#!/bin/bash
# Launch baseline benchmark evaluation with live monitoring dashboard
#
# Usage:
#   ./launch_baseline_benchmark.sh [checkpoint_path] [benchmark] [max_samples] [device] [port]
#
# Examples:
#   ./launch_baseline_benchmark.sh experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt all 100 cuda:0 8050
#   ./launch_baseline_benchmark.sh experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt gsm8k "" cuda:0 8050

set -e  # Exit on error

# Change to BDH root
cd "$(dirname "$0")/.."

# Parse arguments with defaults
CHECKPOINT="${1:-experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt}"
BENCHMARK="${2:-all}"
MAX_SAMPLES="${3:-}"  # Empty means all
DEVICE="${4:-cuda:0}"
PORT="${5:-8050}"

# Generate timestamp for results directory
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULTS_DIR="benchmarks/results/baseline_${TIMESTAMP}"

echo "================================================================================================"
echo "BDH BASELINE BENCHMARK WITH LIVE MONITORING"
echo "================================================================================================"
echo "Checkpoint:    $CHECKPOINT"
echo "Benchmark:     $BENCHMARK"
echo "Max Samples:   ${MAX_SAMPLES:-all}"
echo "Device:        $DEVICE"
echo "Results Dir:   $RESULTS_DIR"
echo "Dashboard:     http://localhost:${PORT}"
echo "================================================================================================"
echo ""

# Check if checkpoint exists
if [ ! -f "$CHECKPOINT" ]; then
    echo "❌ Checkpoint not found: $CHECKPOINT"
    exit 1
fi

# Activate virtual environment if it exists
if [ -d "venv" ]; then
    echo "🔧 Activating virtual environment..."
    source venv/bin/activate
fi

# Start dashboard in background
echo "🚀 Starting dashboard on port ${PORT}..."
nohup python -u benchmarks/dashboard/live_monitor_benchmark.py \
    --results "$RESULTS_DIR" \
    --port "$PORT" > "${RESULTS_DIR}_dashboard.log" 2>&1 &
DASH_PID=$!
echo "   Dashboard PID: $DASH_PID"
echo "   Dashboard URL: http://localhost:${PORT}"
echo "   Dashboard Log: ${RESULTS_DIR}_dashboard.log"
echo ""

# Wait a moment for dashboard to start
sleep 3

# Build benchmark command
BENCH_CMD="python benchmarks/scripts/run_baseline.py --checkpoint $CHECKPOINT --benchmark $BENCHMARK --device $DEVICE --output $RESULTS_DIR"

# Add max-samples if specified
if [ -n "$MAX_SAMPLES" ]; then
    BENCH_CMD="$BENCH_CMD --max-samples $MAX_SAMPLES"
fi

# Run benchmark
echo "🧪 Running baseline benchmark..."
echo "   Command: $BENCH_CMD"
echo ""

# Run in foreground so we can see progress
$BENCH_CMD

# Benchmark complete
echo ""
echo "================================================================================================"
echo "✅ BENCHMARK COMPLETE"
echo "================================================================================================"
echo "Results saved to: $RESULTS_DIR"
echo "Dashboard still running at: http://localhost:${PORT}"
echo ""
echo "To stop the dashboard:"
echo "  kill $DASH_PID"
echo ""
echo "Dashboard log:"
echo "  tail -f ${RESULTS_DIR}_dashboard.log"
echo "================================================================================================"

# Don't kill dashboard - let user view results
# User can kill it manually with: kill $DASH_PID
