#!/bin/bash
# Quick test run to verify dashboard monitoring works

source ../../venv/bin/activate

echo "Starting test run (10 iterations)..."
python train.py --max-iters 10 --batch-size 4 --clean-start > test_training.log 2>&1 &
TRAIN_PID=$!
echo "Training PID: $TRAIN_PID"

# Wait for metrics file
echo "Waiting 15 seconds for metrics file..."
sleep 15

# Find run directory
RUN_DIR=$(ls -td runs/run_* 2>/dev/null | head -1)
echo "Run directory: $RUN_DIR"

# Check metrics file
if [ -f "$RUN_DIR/metrics.jsonl" ]; then
    echo "✓ Metrics file exists"
    echo "You can now start the dashboard in another terminal:"
    echo ""
    echo "  cd /home/todd/olympus/models/BDH"
    echo "  source venv/bin/activate"
    echo "  python -m src.utils.dashboard.live_monitor --auto --port 8050"
    echo ""
    echo "  Dashboard URL: http://localhost:8050"
    echo ""
    echo "Test training will complete in ~5 seconds..."
else
    echo "✗ Metrics file not found yet, wait a bit longer"
fi

# Wait for training to complete
wait $TRAIN_PID
echo "✓ Test training complete"
