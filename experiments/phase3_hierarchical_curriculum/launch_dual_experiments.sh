#!/bin/bash
# Launch Dual Experiments: Spiral vs Random
#
# Runs two experiments simultaneously for controlled comparison:
#   GPU 0: Spiral strategy (fixed geometry)
#   GPU 1: Random strategy (top-k neurons)
#
# Both use the SAME iteration order for apples-to-apples comparison.
#
# Created: 2025-11-04

cd "$(dirname "$0")"
source ../../venv/bin/activate

BDH_ROOT="/home/todd/olympus/models/BDH"
ITERATION_ORDER="iteration_order.json"
MAX_ITERS=100000
BATCH_SIZE=8
LR=0.0003

echo "======================================================================="
echo "Phase 3: Dual Experiments - Spiral vs Random"
echo "======================================================================="
echo ""

# Check if iteration order exists
if [ ! -f "$ITERATION_ORDER" ]; then
    echo "Generating fixed iteration order..."
    python generate_iteration_order.py --seed 42
    echo ""
fi

echo "Configuration:"
echo "  Max iterations: $MAX_ITERS"
echo "  Batch size: $BATCH_SIZE"
echo "  Learning rate: $LR"
echo "  Iteration order: $ITERATION_ORDER (fixed, seed=42)"
echo ""
echo "Experiments:"
echo "  GPU 0: Spiral strategy (fixed geometry)"
echo "  GPU 1: Random strategy (top-k neurons)"
echo ""

# Start GPU 0 experiment (Spiral)
echo "Starting GPU 0 experiment (Spiral)..."
nohup python -u train.py \
    --max-iters $MAX_ITERS \
    --batch-size $BATCH_SIZE \
    --lr $LR \
    --strategy spiral \
    --iteration-order-file $ITERATION_ORDER \
    --device-id 0 \
    --output-dir runs_spiral \
    --checkpoint-interval 5000 \
    --print-interval 100 \
    --clean-start \
    > training_spiral.log 2>&1 &

SPIRAL_PID=$!
echo "  Spiral PID: $SPIRAL_PID"

# Start GPU 1 experiment (Random)
echo "Starting GPU 1 experiment (Random)..."
nohup python -u train.py \
    --max-iters $MAX_ITERS \
    --batch-size $BATCH_SIZE \
    --lr $LR \
    --strategy random \
    --iteration-order-file $ITERATION_ORDER \
    --device-id 1 \
    --output-dir runs_random \
    --checkpoint-interval 5000 \
    --print-interval 100 \
    --clean-start \
    > training_random.log 2>&1 &

RANDOM_PID=$!
echo "  Random PID: $RANDOM_PID"
echo ""

# Start unified dashboard (ONCE for both experiments)
echo "Starting unified dashboard on port 8080..."
cd "$BDH_ROOT"

nohup python -u -m src.utils.dashboard.app --port 8080 \
    > /tmp/unified_dashboard.log 2>&1 &

DASH_PID=$!
echo "  Dashboard PID: $DASH_PID"
echo ""

echo "======================================================================="
echo "✓ Dual Experiments Launched Successfully"
echo "======================================================================="
echo ""
echo "Monitoring:"
echo "  Unified Dashboard: http://localhost:8080"
echo "    (auto-discovers both experiments)"
echo ""
echo "  Spiral training log: tail -f experiments/phase3_hierarchical_curriculum/training_spiral.log"
echo "  Random training log: tail -f experiments/phase3_hierarchical_curriculum/training_random.log"
echo ""
echo "GPU Monitoring:"
echo "  watch -n 2 nvidia-smi"
echo ""
echo "Experiments:"
echo "  GPU 0 (Spiral): PID $SPIRAL_PID → runs_spiral/"
echo "  GPU 1 (Random): PID $RANDOM_PID → runs_random/"
echo ""
echo "To stop:"
echo "  kill $SPIRAL_PID  # Stop spiral experiment"
echo "  kill $RANDOM_PID  # Stop random experiment"
echo "  kill $DASH_PID    # Stop dashboard"
echo ""
echo "Both experiments use SAME iteration order (iteration_order.json)"
echo "This ensures controlled comparison (apples-to-apples)."
echo "======================================================================="
