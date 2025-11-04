#!/bin/bash
# Launch Phase 1 Revised training with live dashboard
#
# Trains model on unified curriculum to convergence (NOT grokking)
# Uses GPU 0 (Phase 2 uses GPU 1)
# Expected duration: 1-2 days

set -e

cd "$(dirname "$0")"

echo "================================================================================================"
echo "PHASE 1 REVISED: UNIFIED CURRICULUM TO CONVERGENCE"
echo "================================================================================================"
echo "Goal:         Train to convergence (NOT grokking) for baseline comparison"
echo "GPU:          cuda:0 (Phase 2 uses cuda:1)"
echo "Duration:     1-2 days (vs 7-10 days for Phase 2 grokking)"
echo "Dashboard:    http://localhost:8052"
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
RUN_NAME="convergence_${TIMESTAMP}"
RUN_DIR="${EXPERIMENT_DIR}/runs/${RUN_NAME}"
DASHBOARD_LOG="${EXPERIMENT_DIR}/runs/${RUN_NAME}_dashboard.log"

# Create run directory structure for dashboard
echo "📁 Creating run directory: ${RUN_DIR}"
mkdir -p "${RUN_DIR}/checkpoints"
touch "${RUN_DIR}/metrics.jsonl"  # Create empty metrics file for dashboard

# Start dashboard in background
echo "🚀 Starting dashboard on port 8052..."
nohup python -u -m src.utils.dashboard.live_monitor \
    --experiment "phase1_unified_convergence/runs/${RUN_NAME}" \
    --port 8052 > "$DASHBOARD_LOG" 2>&1 &
DASH_PID=$!
echo "   Dashboard PID: $DASH_PID"
echo "   Dashboard URL: http://localhost:8052"
echo "   Dashboard log: $DASHBOARD_LOG"
echo ""

# Wait for dashboard to start
sleep 3

# Launch training
echo "🔄 Starting training..."
echo ""

cd "${BDH_ROOT}/experiments/phase1_unified_convergence/code"

# Run training with same run name
python train_convergence.py --run-name "${RUN_NAME}"

echo ""
echo "================================================================================================"
echo "Training completed (convergence detected or max iterations reached)"
echo "================================================================================================"
echo "Dashboard still running at: http://localhost:8052"
echo "Dashboard PID: $DASH_PID"
echo ""
echo "Next steps:"
echo "  1. View final results in dashboard"
echo "  2. Run benchmarks on converged model"
echo "  3. Compare to Phase 2 (when grokking completes)"
echo ""
echo "To stop dashboard:"
echo "  kill $DASH_PID"
echo "================================================================================================"
