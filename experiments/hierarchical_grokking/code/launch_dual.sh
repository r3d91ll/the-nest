#!/bin/bash
#
# Dual Grokking Experiment Launch Script
#
# Launches both spiral and random grokking experiments in parallel:
# - Random model on GPU 0 (Port 8052)
# - Spiral model on GPU 1 (Port 8053)
#
# Each experiment resumes from its converged checkpoint and cycles through
# the curriculum to induce grokking behavior.
#

set -e  # Exit on error

cd "$(dirname "$0")"
source ../../../venv/bin/activate

# Configuration
BDH_ROOT="/home/todd/olympus/models/BDH"
RANDOM_CHECKPOINT="$BDH_ROOT/experiments/hierarchical_random/runs/run_20251104_171159/checkpoints/checkpoint_iter_3658.pt"
SPIRAL_CHECKPOINT="$BDH_ROOT/experiments/hierarchical_spiral/runs/run_20251104_171156/checkpoints/checkpoint_iter_4280.pt"
ITERATION_ORDER="../data/iteration_order.json"

# Training parameters
MAX_CYCLES=50
BATCH_SIZE=1
LR=0.0003
CHECKPOINT_INTERVAL=5000
PRINT_INTERVAL=100

echo "================================================================"
echo "DUAL GROKKING EXPERIMENT LAUNCH"
echo "================================================================"
echo ""
echo "Random Model (GPU 0, Port 8052):"
echo "  Checkpoint: checkpoint_iter_3658.pt"
echo "  Baseline: Loss 0.0908, Convergence 91.1%"
echo ""
echo "Spiral Model (GPU 1, Port 8053):"
echo "  Checkpoint: checkpoint_iter_4280.pt"
echo "  Baseline: Loss 0.5502, Convergence 90.1%"
echo ""
echo "Configuration:"
echo "  Max cycles: $MAX_CYCLES"
echo "  Batch size: $BATCH_SIZE"
echo "  Learning rate: $LR"
echo ""
echo "================================================================"
echo ""

# Verify checkpoints exist
if [ ! -f "$RANDOM_CHECKPOINT" ]; then
    echo "ERROR: Random checkpoint not found: $RANDOM_CHECKPOINT"
    exit 1
fi

if [ ! -f "$SPIRAL_CHECKPOINT" ]; then
    echo "ERROR: Spiral checkpoint not found: $SPIRAL_CHECKPOINT"
    exit 1
fi

if [ ! -f "$ITERATION_ORDER" ]; then
    echo "ERROR: Iteration order file not found: $ITERATION_ORDER"
    exit 1
fi

echo "✓ All checkpoints and data files verified"
echo ""

# Launch Random model (GPU 0)
echo "Starting Random model on GPU 0..."
nohup python -u train_grokking.py \
    --checkpoint "$RANDOM_CHECKPOINT" \
    --strategy random \
    --max-cycles $MAX_CYCLES \
    --batch-size $BATCH_SIZE \
    --lr $LR \
    --checkpoint-interval $CHECKPOINT_INTERVAL \
    --print-interval $PRINT_INTERVAL \
    --iteration-order-file "$ITERATION_ORDER" \
    --device-id 0 \
    --output-dir ../runs \
    --clean-start \
    > ../random_training.log 2>&1 &

RANDOM_PID=$!
echo "  Random model PID: $RANDOM_PID"

# Small delay between launches
sleep 2

# Launch Spiral model (GPU 1)
echo "Starting Spiral model on GPU 1..."
nohup python -u train_grokking.py \
    --checkpoint "$SPIRAL_CHECKPOINT" \
    --strategy spiral \
    --max-cycles $MAX_CYCLES \
    --batch-size $BATCH_SIZE \
    --lr $LR \
    --checkpoint-interval $CHECKPOINT_INTERVAL \
    --print-interval $PRINT_INTERVAL \
    --iteration-order-file "$ITERATION_ORDER" \
    --device-id 1 \
    --output-dir ../runs \
    --clean-start \
    > ../spiral_training.log 2>&1 &

SPIRAL_PID=$!
echo "  Spiral model PID: $SPIRAL_PID"
echo ""

# Wait for log files to be created
echo "Waiting 480 seconds for metrics files to be created..."
echo "(This ensures dashboard has data to display)"
sleep 480

# Find the latest run directories
cd "$BDH_ROOT/experiments/hierarchical_grokking/runs"
RANDOM_RUN=$(ls -td random_grokking_* 2>/dev/null | head -1)
SPIRAL_RUN=$(ls -td spiral_grokking_* 2>/dev/null | head -1)

if [ -z "$RANDOM_RUN" ] || [ -z "$SPIRAL_RUN" ]; then
    echo "WARNING: Could not find run directories. Dashboards will not start."
    echo "Check training logs for errors:"
    echo "  tail -f $BDH_ROOT/experiments/hierarchical_grokking/random_training.log"
    echo "  tail -f $BDH_ROOT/experiments/hierarchical_grokking/spiral_training.log"
    exit 1
fi

echo ""
echo "Run directories found:"
echo "  Random: $RANDOM_RUN"
echo "  Spiral: $SPIRAL_RUN"
echo ""

# Launch Random dashboard (Port 8052)
echo "Starting Random dashboard on port 8052..."
cd "$BDH_ROOT"
nohup python -u -m src.utils.dashboard.live_monitor \
    --experiment "hierarchical_grokking/runs/$RANDOM_RUN" \
    --port 8052 \
    --host "0.0.0.0" \
    > "experiments/hierarchical_grokking/random_dashboard.log" 2>&1 &

RANDOM_DASH_PID=$!
echo "  Random dashboard PID: $RANDOM_DASH_PID"

# Launch Spiral dashboard (Port 8053)
echo "Starting Spiral dashboard on port 8053..."
nohup python -u -m src.utils.dashboard.live_monitor \
    --experiment "hierarchical_grokking/runs/$SPIRAL_RUN" \
    --port 8053 \
    --host "0.0.0.0" \
    > "experiments/hierarchical_grokking/spiral_dashboard.log" 2>&1 &

SPIRAL_DASH_PID=$!
echo "  Spiral dashboard PID: $SPIRAL_DASH_PID"

echo ""
echo "================================================================"
echo "ALL PROCESSES LAUNCHED"
echo "================================================================"
echo ""
echo "Training PIDs:"
echo "  Random (GPU 0): $RANDOM_PID"
echo "  Spiral (GPU 1): $SPIRAL_PID"
echo ""
echo "Dashboard PIDs:"
echo "  Random (Port 8052): $RANDOM_DASH_PID"
echo "  Spiral (Port 8053): $SPIRAL_DASH_PID"
echo ""
echo "Dashboard URLs:"
echo "  Random: http://localhost:8052"
echo "  Spiral: http://localhost:8053"
echo ""
echo "Monitor Training:"
echo "  tail -f experiments/hierarchical_grokking/random_training.log"
echo "  tail -f experiments/hierarchical_grokking/spiral_training.log"
echo ""
echo "Monitor Dashboards:"
echo "  tail -f experiments/hierarchical_grokking/random_dashboard.log"
echo "  tail -f experiments/hierarchical_grokking/spiral_dashboard.log"
echo ""
echo "GPU Monitoring:"
echo "  watch -n 1 nvidia-smi"
echo ""
echo "================================================================"
