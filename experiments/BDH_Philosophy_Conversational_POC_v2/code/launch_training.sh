#!/bin/bash
# Launch POC v2 Training with LR Decay
# GPU1 (v1 is on GPU0)

cd "$(dirname "$0")"
source ../../../venv/bin/activate

echo "========================================================================"
echo "BDH Philosophy Conversational POC v2 - Training with LR Decay"
echo "========================================================================"
echo ""
echo "Hypothesis: Natural conversational data drives iteration-depth"
echo "            specialization through Hebbian self-organization"
echo ""
echo "v2 Changes: Cosine LR decay starting at iteration 30K"
echo "            LR: 1e-4 → 1e-5 (prevents late-training instability)"
echo ""
echo "Device: cuda:1 (GPU1)"
echo "Expected time: ~5 hours"
echo ""
echo "========================================================================"
echo ""

# Start training in a detached screen session
SCREEN_NAME="train_phil_poc_v2"
screen -dmS "$SCREEN_NAME" bash -c "source ../../../venv/bin/activate && python3 -u train.py --clean-start > ../training.log 2>&1"

echo "✓ Training started in screen session: $SCREEN_NAME"
echo "  Log: experiments/BDH_Philosophy_Conversational_POC_v2/training.log"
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
