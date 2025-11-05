#!/bin/bash
#
# Layer 0 Control Study - Dual Launch Script
#
# Launches both control and experimental models in parallel:
# - Control (No Constraint) on GPU 0 (Port 8054)
# - Experimental (Random 256) on GPU 1 (Port 8055)
#
# This validates whether the Layer 0 primitive constraint improves or degrades learning.
#

set -e  # Exit on error

cd "$(dirname "$0")"
source ../../../venv/bin/activate

# Configuration
BDH_ROOT="/home/todd/olympus/models/BDH"
ITERATION_ORDER="../data/iteration_order.json"

# Training parameters
MAX_ITERS=100000
BATCH_SIZE=1
LR=0.0003
CHECKPOINT_INTERVAL=5000
PRINT_INTERVAL=100

echo "================================================================"
echo "LAYER 0 CONTROL STUDY - DUAL LAUNCH"
echo "================================================================"
echo ""
echo "Control Model (GPU 0, Port 8054):"
echo "  Strategy: none (no Layer 0 constraint)"
echo "  Layer 0: All 16,384 neurons active (100%)"
echo "  Hypothesis: Baseline performance"
echo ""
echo "Experimental Model (GPU 1, Port 8055):"
echo "  Strategy: random (top-k 256)"
echo "  Layer 0: 256 neurons active (1.56%)"
echo "  Hypothesis: Constraint improves learning"
echo ""
echo "Configuration:"
echo "  Max iterations: $MAX_ITERS (auto-stop at 90% convergence)"
echo "  Batch size: $BATCH_SIZE"
echo "  Learning rate: $LR"
echo ""
echo "================================================================"
echo ""

# Verify iteration order file
if [ ! -f "$ITERATION_ORDER" ]; then
    echo "ERROR: Iteration order file not found: $ITERATION_ORDER"
    exit 1
fi

echo "✓ Iteration order file verified"
echo ""

# Launch Control model (No Constraint) - GPU 0
echo "Starting Control model (no constraint) on GPU 0..."
nohup python -u train.py \
    --strategy none \
    --max-iters $MAX_ITERS \
    --batch-size $BATCH_SIZE \
    --lr $LR \
    --checkpoint-interval $CHECKPOINT_INTERVAL \
    --print-interval $PRINT_INTERVAL \
    --iteration-order-file "$ITERATION_ORDER" \
    --device-id 0 \
    --output-dir ../runs \
    --clean-start \
    > ../control_training.log 2>&1 &

CONTROL_PID=$!
echo "  Control model PID: $CONTROL_PID"

# Small delay between launches
sleep 2

# Launch Experimental model (Random 256) - GPU 1
echo "Starting Experimental model (random 256) on GPU 1..."
nohup python -u train.py \
    --strategy random \
    --max-iters $MAX_ITERS \
    --batch-size $BATCH_SIZE \
    --lr $LR \
    --checkpoint-interval $CHECKPOINT_INTERVAL \
    --print-interval $PRINT_INTERVAL \
    --iteration-order-file "$ITERATION_ORDER" \
    --device-id 1 \
    --output-dir ../runs \
    --clean-start \
    > ../experimental_training.log 2>&1 &

EXPERIMENTAL_PID=$!
echo "  Experimental model PID: $EXPERIMENTAL_PID"
echo ""

# Wait for log files to be created
echo "Waiting 480 seconds for metrics files to be created..."
echo "(This ensures dashboard has data to display)"
sleep 480

# Find the latest run directories
cd "$BDH_ROOT/experiments/layer0_control_study/runs"
CONTROL_RUN=$(ls -td run_* 2>/dev/null | grep -v experimental | head -1)
EXPERIMENTAL_RUN=$(ls -td run_* 2>/dev/null | grep experimental -A 1 | tail -1)

# If naming didn't work, just grab the two most recent
if [ -z "$CONTROL_RUN" ] || [ -z "$EXPERIMENTAL_RUN" ]; then
    ALL_RUNS=($(ls -td run_* 2>/dev/null))
    CONTROL_RUN="${ALL_RUNS[1]}"  # Second most recent (control started first)
    EXPERIMENTAL_RUN="${ALL_RUNS[0]}"  # Most recent
fi

if [ -z "$CONTROL_RUN" ] || [ -z "$EXPERIMENTAL_RUN" ]; then
    echo "WARNING: Could not find run directories. Dashboards will not start."
    echo "Check training logs for errors:"
    echo "  tail -f $BDH_ROOT/experiments/layer0_control_study/control_training.log"
    echo "  tail -f $BDH_ROOT/experiments/layer0_control_study/experimental_training.log"
    exit 1
fi

echo ""
echo "Run directories found:"
echo "  Control: $CONTROL_RUN"
echo "  Experimental: $EXPERIMENTAL_RUN"
echo ""

# Launch Control dashboard (Port 8054)
echo "Starting Control dashboard on port 8054..."
cd "$BDH_ROOT"
nohup python -u -m src.utils.dashboard.live_monitor \
    --experiment "layer0_control_study/runs/$CONTROL_RUN" \
    --port 8054 \
    --host "0.0.0.0" \
    > "experiments/layer0_control_study/control_dashboard.log" 2>&1 &

CONTROL_DASH_PID=$!
echo "  Control dashboard PID: $CONTROL_DASH_PID"

# Launch Experimental dashboard (Port 8055)
echo "Starting Experimental dashboard on port 8055..."
nohup python -u -m src.utils.dashboard.live_monitor \
    --experiment "layer0_control_study/runs/$EXPERIMENTAL_RUN" \
    --port 8055 \
    --host "0.0.0.0" \
    > "experiments/layer0_control_study/experimental_dashboard.log" 2>&1 &

EXPERIMENTAL_DASH_PID=$!
echo "  Experimental dashboard PID: $EXPERIMENTAL_DASH_PID"

echo ""
echo "================================================================"
echo "ALL PROCESSES LAUNCHED"
echo "================================================================"
echo ""
echo "Training PIDs:"
echo "  Control (GPU 0, no constraint): $CONTROL_PID"
echo "  Experimental (GPU 1, random 256): $EXPERIMENTAL_PID"
echo ""
echo "Dashboard PIDs:"
echo "  Control (Port 8054): $CONTROL_DASH_PID"
echo "  Experimental (Port 8055): $EXPERIMENTAL_DASH_PID"
echo ""
echo "Dashboard URLs:"
echo "  Control: http://localhost:8054"
echo "  Experimental: http://localhost:8055"
echo ""
echo "Monitor Training:"
echo "  tail -f experiments/layer0_control_study/control_training.log"
echo "  tail -f experiments/layer0_control_study/experimental_training.log"
echo ""
echo "Monitor Dashboards:"
echo "  tail -f experiments/layer0_control_study/control_dashboard.log"
echo "  tail -f experiments/layer0_control_study/experimental_dashboard.log"
echo ""
echo "GPU Monitoring:"
echo "  watch -n 1 nvidia-smi"
echo ""
echo "Expected Runtime: 2-4 hours (both models to 90% convergence)"
echo ""
echo "================================================================"
echo "CRITICAL: This is the baseline validation experiment."
echo "Results determine if Layer 0 constraint hypothesis is valid."
echo "================================================================"
