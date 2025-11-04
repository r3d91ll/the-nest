#!/bin/bash
# Launch Phase 3 Training with Live Dashboard
#
# This script:
# 1. Starts training in background
# 2. Waits for metrics files to be created
# 3. Launches centralized dashboard for monitoring
#
# Created: 2025-11-04

cd "$(dirname "$0")"

# Activate venv
source ../../venv/bin/activate

# Configuration
EXPERIMENT_PATH="phase3_hierarchical_curriculum/runs"
BDH_ROOT="/home/todd/olympus/models/BDH"
MAX_ITERS=100000
BATCH_SIZE=8  # Reduced from 32 to fit GPU memory (44GB with 8192 neurons/head)
LR=0.0003

# Auto-detect available port (8050 or 8049)
PORT=8050
if lsof -Pi :8050 -sTCP:LISTEN -t >/dev/null 2>&1; then
    echo "Port 8050 in use, trying 8049..."
    PORT=8049
    if lsof -Pi :8049 -sTCP:LISTEN -t >/dev/null 2>&1; then
        echo "ERROR: Both ports 8049 and 8050 are in use!"
        exit 1
    fi
fi

echo "======================================================================="
echo "Phase 3: Hierarchical Curriculum Pre-Training"
echo "======================================================================="
echo ""
echo "Configuration:"
echo "  Max iterations: $MAX_ITERS"
echo "  Batch size: $BATCH_SIZE"
echo "  Learning rate: $LR"
echo "  Layer 0 constraint: ENABLED (256 center neurons)"
echo "  Dashboard port: $PORT"
echo ""

# Start training in background
echo "Starting training..."
nohup python -u train.py \
    --max-iters $MAX_ITERS \
    --batch-size $BATCH_SIZE \
    --lr $LR \
    --checkpoint-interval 5000 \
    --print-interval 100 \
    --clean-start \
    > training.log 2>&1 &

TRAIN_PID=$!
echo "Training PID: $TRAIN_PID"
echo ""

# Wait for metrics file to be created
echo "Waiting 60 seconds for metrics files to be created..."
sleep 60

# Find the most recent run directory
RUN_DIR=$(ls -td runs/run_* 2>/dev/null | head -1)

if [ -z "$RUN_DIR" ]; then
    echo "ERROR: No run directory found!"
    echo "Training may have failed to start. Check training.log"
    exit 1
fi

echo "Run directory: $RUN_DIR"

# Verify metrics file exists
METRICS_FILE="$RUN_DIR/metrics.jsonl"
if [ ! -f "$METRICS_FILE" ]; then
    echo "WARNING: Metrics file not found yet: $METRICS_FILE"
    echo "Dashboard will start anyway and wait for metrics..."
fi

# Launch centralized dashboard
echo ""
echo "Launching dashboard..."
cd "$BDH_ROOT"

# Use centralized dashboard with auto-detection
nohup python -u -m src.utils.dashboard.live_monitor \
    --auto \
    --port "$PORT" \
    --host "0.0.0.0" \
    > "experiments/$EXPERIMENT_PATH/../dashboard.log" 2>&1 &

DASH_PID=$!

echo "Dashboard PID: $DASH_PID"
echo ""
echo "======================================================================="
echo "✓ Phase 3 Training Launched Successfully"
echo "======================================================================="
echo ""
echo "Monitoring:"
echo "  Dashboard: http://localhost:$PORT"
echo "  Training log: tail -f training.log"
echo "  Dashboard log: tail -f dashboard.log"
echo ""
echo "Training info:"
echo "  Process ID: $TRAIN_PID"
echo "  Output: $RUN_DIR"
echo "  PostgreSQL: bdh_phase3_pretraining (10,000 iterations)"
echo ""
echo "To stop:"
echo "  kill $TRAIN_PID  # Stop training"
echo "  kill $DASH_PID   # Stop dashboard"
echo "======================================================================="
