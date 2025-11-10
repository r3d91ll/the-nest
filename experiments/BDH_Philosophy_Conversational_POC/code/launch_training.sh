#!/bin/bash
# Launch POC Run 2 - Lower Learning Rate (LR=5e-5)
# GPU0

cd "$(dirname "$0")"
source ../../../venv/bin/activate

echo "========================================================================"
echo "BDH Philosophy Conversational POC - Run 2 (LR=5e-5)"
echo "========================================================================"
echo ""
echo "Run 1 Results (LR=1e-4): UNSTABLE"
echo "  - Peak accuracy: 86.3%"
echo "  - Final volatility: Loss swings 0.59-1.71 (Δ1.119)"
echo "  - Never converged despite 58K iterations"
echo ""
echo "Run 2 Changes:"
echo "  - Learning Rate: 5e-5 (50% reduction from Run 1)"
echo "  - Goal: Stable convergence to 75-80% accuracy"
echo "  - Success: Volatility <0.5 in final iterations"
echo ""
echo "Device: cuda:0 (GPU0)"
echo "Expected time: ~5 hours"
echo ""
echo "========================================================================"
echo ""

# Start training in a detached screen session
SCREEN_NAME="train_phil_poc"
screen -dmS "$SCREEN_NAME" bash -c "source ../../../venv/bin/activate && python3 -u train.py --clean-start > ../training.log 2>&1"

echo "✓ Training started in screen session: $SCREEN_NAME"
echo "  Log: experiments/BDH_Philosophy_Conversational_POC/training.log"
echo ""
echo "Monitor training:"
echo "  screen -r $SCREEN_NAME           # Attach to screen session"
echo "  tail -f ../training.log          # Watch logs"
echo ""
echo "Launch unified dashboard (from BDH root):"
echo "  python3 -m src.utils.dashboard_v2.app --port 8081"
echo "  # Access at: http://localhost:8081"
echo ""
echo "Stop training:"
echo "  screen -S $SCREEN_NAME -X quit   # Kill screen session"
echo ""
echo "========================================================================"
