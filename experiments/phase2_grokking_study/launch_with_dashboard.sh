#!/bin/bash
# Launch Phase 2 training with live dashboard
#
# Trains model until grokking detected (extended training beyond convergence)
# Uses GPU 1 (Phase 1 uses GPU 0)
# Expected duration: 7-10 days

set -e

cd "$(dirname "$0")"

echo "================================================================================================"
echo "PHASE 2: GROKKING STUDY"
echo "================================================================================================"
echo "Goal:         Train until grokking detected (extended beyond convergence)"
echo "GPU:          cuda:1 (Phase 1 uses cuda:0)"
echo "Duration:     7-10 days (vs 1-2 days for Phase 1 convergence)"
echo "Dashboard:    http://localhost:8050"
echo "================================================================================================"
echo ""

# Build absolute paths
EXPERIMENT_DIR="$(pwd)"
BDH_ROOT="$(cd ../.. && pwd)"

# Activate virtual environment
cd "$BDH_ROOT"
if [ -d "venv" ]; then
    echo "🔧 Activating virtual environment..."
    source venv/bin/activate
fi

# Get latest run directory (or will be created by training script)
TIMESTAMP=$(date +%Y%m%d_%H%M%S)
RUN_NAME="grokking_${TIMESTAMP}"
RUN_DIR="${EXPERIMENT_DIR}/runs/${RUN_NAME}"
DASHBOARD_LOG="${EXPERIMENT_DIR}/runs/${RUN_NAME}_dashboard.log"

# Create run directory structure for dashboard
echo "📁 Creating run directory: ${RUN_DIR}"
mkdir -p "${RUN_DIR}/checkpoints"
touch "${RUN_DIR}/metrics.jsonl"  # Create empty metrics file for dashboard

# Start dashboard in background
echo "🚀 Starting dashboard on port 8050..."
nohup python -u -m src.utils.dashboard.live_monitor \
    --experiment "phase2_grokking_study/runs/${RUN_NAME}" \
    --port 8050 > "$DASHBOARD_LOG" 2>&1 &
DASH_PID=$!
echo "   Dashboard PID: $DASH_PID"
echo "   Dashboard URL: http://localhost:8050"
echo "   Dashboard log: $DASHBOARD_LOG"
echo ""

# Wait for dashboard to start
sleep 3

# Launch training
echo "🔄 Starting training..."
echo ""

cd "${BDH_ROOT}/experiments/phase2_grokking_study/code"

# Run training with same run name
python train_grokking.py --run-name "${RUN_NAME}"

echo ""
echo "================================================================================================"
echo "Training completed (grokking detected or max iterations reached)"
echo "================================================================================================"
echo "Dashboard still running at: http://localhost:8050"
echo "Dashboard PID: $DASH_PID"
echo ""
echo "Next steps:"
echo "  1. View final results in dashboard"
echo "  2. Run benchmarks on grokked model"
echo "  3. Compare to Phase 1 (convergence-only model)"
echo ""
echo "To stop dashboard:"
echo "  kill $DASH_PID"
echo "================================================================================================"
