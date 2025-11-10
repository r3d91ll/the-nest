#!/bin/bash
# Launch POC v4 - Pure Hebbian Learning (No Backprop)
# GPU1 (can run concurrently with v3 on GPU0)

cd "$(dirname "$0")"
source ../../../venv/bin/activate

echo "========================================================================"
echo "BDH Philosophy Conversational POC v4 - PURE HEBBIAN LEARNING"
echo "========================================================================"
echo ""
echo "Strategy: Resume from v1's final checkpoint, disable backpropagation"
echo "          entirely, rely ONLY on Hebbian learning"
echo ""
echo "Hypothesis: Activity-dependent synaptic strengthening (Hebbian) can"
echo "            maintain or adapt model without gradient descent"
echo ""
echo "⚠️  NO BACKPROPAGATION - Pure Hebbian only"
echo "Device: cuda:1 (GPU1)"
echo "Expected time: ~5 hours"
echo ""
echo "========================================================================"
echo ""

# Check if v1 checkpoint exists
V1_CHECKPOINT="../../BDH_Philosophy_Conversational_POC/runs/20251109_010908/checkpoints/checkpoint_final.pt"
if [ ! -f "$V1_CHECKPOINT" ]; then
    echo "⚠️  Waiting for v1 to complete and create final checkpoint..."
    echo "   Expected location: $V1_CHECKPOINT"
    echo ""
    echo "   v1 is currently running. This script will exit."
    echo "   Re-run when v1 completes."
    exit 1
fi

echo "✓ Found v1 checkpoint: $V1_CHECKPOINT"
echo ""

# Start training in a detached screen session
SCREEN_NAME="train_phil_poc_v4"
screen -dmS "$SCREEN_NAME" bash -c "source ../../../venv/bin/activate && python3 -u train.py --clean-start > ../training.log 2>&1"

echo "✓ Training started in screen session: $SCREEN_NAME"
echo "  Log: experiments/BDH_Philosophy_Conversational_POC_v4/training.log"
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
echo "List all training sessions:"
echo "  screen -ls"
echo ""
echo "========================================================================"
echo ""
echo "Note: v4 can run concurrently with v3"
echo "      v3 on GPU0 (Hebbian + Backprop with LR decay)"
echo "      v4 on GPU1 (Hebbian only, no backprop)"
echo ""
echo "========================================================================"
