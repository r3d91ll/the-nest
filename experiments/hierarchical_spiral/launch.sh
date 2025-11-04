#!/bin/bash
# Launch Spiral Experiment (Training Only)
# GPU 1, Fixed Geometry Mapping

cd "$(dirname "$0")"
source ../../../venv/bin/activate

echo "=========================================="
echo "Hierarchical Spiral Experiment"
echo "=========================================="
echo "GPU: 1"
echo "Strategy: Spiral (fixed geometry)"
echo "Architecture: 12L × 1024D × 16H (403M params)"
echo "Output: runs/"
echo "=========================================="
echo ""

# Training parameters
MAX_ITERS=100000
BATCH_SIZE=1  # Reduced for 403M param model
LR=0.0003
CHECKPOINT_INTERVAL=5000
PRINT_INTERVAL=100

# Start training on GPU 1
nohup python -u train.py \
    --max-iters $MAX_ITERS \
    --batch-size $BATCH_SIZE \
    --lr $LR \
    --strategy spiral \
    --iteration-order-file ../phase3_hierarchical_curriculum/iteration_order.json \
    --device-id 1 \
    --output-dir runs \
    --checkpoint-interval $CHECKPOINT_INTERVAL \
    --print-interval $PRINT_INTERVAL \
    --clean-start \
    > training.log 2>&1 &

TRAIN_PID=$!
echo "Training PID: $TRAIN_PID"
echo "Monitor: tail -f training.log"
echo ""
echo "Training started successfully!"
