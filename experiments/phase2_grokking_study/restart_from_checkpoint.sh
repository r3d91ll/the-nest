#!/bin/bash
# Restart Phase 2 training from latest checkpoint with dashboard
#
# Usage:
#   ./restart_from_checkpoint.sh [checkpoint_path]
#
# If checkpoint path not provided, uses latest checkpoint from most recent run

set -e

cd "$(dirname "$0")"

# Find latest checkpoint if not provided
if [ -z "$1" ]; then
    LATEST_RUN=$(ls -td runs/grokking_*/ | head -1)
    CHECKPOINT=$(ls -t "${LATEST_RUN}/checkpoints/checkpoint_iter_"*.pt | head -1)
    echo "📂 Auto-detected latest checkpoint: $CHECKPOINT"
else
    CHECKPOINT="$1"
    LATEST_RUN=$(dirname $(dirname "$CHECKPOINT"))
    echo "📂 Using specified checkpoint: $CHECKPOINT"
fi

# Verify checkpoint exists
if [ ! -f "$CHECKPOINT" ]; then
    echo "❌ Checkpoint not found: $CHECKPOINT"
    exit 1
fi

# Extract run directory and iteration number
RUN_DIR=$(dirname $(dirname "$CHECKPOINT"))
ITER=$(basename "$CHECKPOINT" | sed 's/checkpoint_iter_//;s/.pt//')

echo "================================================================================================"
echo "RESTARTING PHASE 2 GROKKING STUDY"
echo "================================================================================================"
echo "Run directory: $RUN_DIR"
echo "Checkpoint:    $CHECKPOINT"
echo "Iteration:     $ITER"
echo "Resuming from: $((ITER + 1))"
echo "Dashboard:     http://localhost:8051"
echo "================================================================================================"
echo ""

# Build absolute paths
EXPERIMENT_DIR="$(pwd)"
BDH_ROOT="$(cd ../.. && pwd)"  # Go up 2 levels to BDH root
ABS_CHECKPOINT="${EXPERIMENT_DIR}/${CHECKPOINT}"
DASHBOARD_LOG="${EXPERIMENT_DIR}/${RUN_DIR}_dashboard_resumed.log"

# Activate virtual environment
cd "$BDH_ROOT"
if [ -d "venv" ]; then
    echo "🔧 Activating virtual environment..."
    source venv/bin/activate
fi

# Start dashboard in background
echo "🚀 Starting dashboard on port 8051..."
nohup python -u -m src.utils.dashboard.live_monitor \
    --experiment "phase2_grokking_study/${RUN_DIR}" \
    --port 8051 > "$DASHBOARD_LOG" 2>&1 &
DASH_PID=$!
echo "   Dashboard PID: $DASH_PID"
echo "   Dashboard URL: http://localhost:8051"
echo "   Dashboard log: $DASHBOARD_LOG"
echo ""

# Wait for dashboard to start
sleep 3

# Resume training
echo "🔄 Resuming training from iteration $((ITER + 1))..."
echo ""

cd "${BDH_ROOT}/experiments/phase2_grokking_study/code"

# Run training with resume flag
python train_grokking.py --resume "$ABS_CHECKPOINT"

echo ""
echo "================================================================================================"
echo "Training completed or stopped"
echo "================================================================================================"
echo "Dashboard still running at: http://localhost:8051"
echo "Dashboard PID: $DASH_PID"
echo ""
echo "To stop dashboard:"
echo "  kill $DASH_PID"
echo "================================================================================================"
