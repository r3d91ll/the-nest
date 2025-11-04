#!/bin/bash
# Launch reward-based benchmark evaluation with live monitoring dashboard
#
# Usage:
#   ./launch_reward_benchmark.sh [checkpoint_path] [benchmark] [reward_iterations] [max_samples] [device] [port]
#
# Examples:
#   ./launch_reward_benchmark.sh experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt all 100 50 cuda:0 8051
#   ./launch_reward_benchmark.sh experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt gsm8k 100 "" cuda:0 8051

set -e  # Exit on error

# Change to BDH root
cd "$(dirname "$0")/.."

# Parse arguments with defaults
CHECKPOINT="${1:-experiments/phase1_text_enrichment/runs/liberal_education/checkpoint_iter_45000.pt}"
BENCHMARK="${2:-all}"
REWARD_ITERS="${3:-100}"
MAX_SAMPLES="${4:-}"  # Empty means all
DEVICE="${5:-cuda:0}"
PORT="${6:-8051}"

# Generate timestamp for results directory
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RESULTS_DIR="benchmarks/results/reward_${TIMESTAMP}"

echo "================================================================================================"
echo "BDH REWARD-BASED BENCHMARK WITH LIVE MONITORING"
echo "================================================================================================"
echo "Checkpoint:        $CHECKPOINT"
echo "Benchmark:         $BENCHMARK"
echo "Reward Iterations: $REWARD_ITERS"
echo "Max Samples:       ${MAX_SAMPLES:-all}"
echo "Device:            $DEVICE"
echo "Results Dir:       $RESULTS_DIR"
echo "Dashboard:         http://localhost:${PORT}"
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
BENCH_CMD="python benchmarks/scripts/run_with_rewards.py --checkpoint $CHECKPOINT --benchmark $BENCHMARK --reward-iterations $REWARD_ITERS --device $DEVICE --output $RESULTS_DIR"

# Add max-samples if specified
if [ -n "$MAX_SAMPLES" ]; then
    BENCH_CMD="$BENCH_CMD --max-samples $MAX_SAMPLES"
fi

# Run benchmark
echo "🧪 Running reward-based benchmark..."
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
