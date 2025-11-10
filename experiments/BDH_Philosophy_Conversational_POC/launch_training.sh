#!/bin/bash
# Launch BDH Philosophy Conversational POC Training
# TRAINING ONLY - Dashboard launches separately from BDH root

cd "$(dirname "$0")"
source ../../venv/bin/activate

echo "========================================================================"
echo "BDH Philosophy Conversational POC - TRAINING"
echo "========================================================================"
echo ""
echo "Hypothesis: Natural conversational philosophy data drives iteration-depth"
echo "            specialization through Hebbian self-organization, WITHOUT"
echo "            pedagogical staging or architectural constraints."
echo ""
echo "Dataset: 15M characters (25% classical, 75% CS Stack Exchange)"
echo "Model: 12 iterations × 1024D × 8 heads (~403M params)"
echo "Training: block_size=256, 58,593 iterations (~5 hours)"
echo ""
echo "Stop condition: Completion at 58,593 iterations"
echo ""
echo "Expected results:"
echo "  - No plateau (unlike pedagogical experiments that stalled at 15-20K)"
echo "  - Iteration-depth specialization emerges naturally"
echo "  - Better inference quality (concepts vs rote memorization)"
echo ""
echo "========================================================================"
echo ""

# Check if dataset exists
if [ ! -f "data/interleaved_15M.txt" ]; then
    echo "⚠ Dataset not found: data/interleaved_15M.txt"
    echo ""
    echo "Building dataset first..."
    python code/build_dataset.py
    echo ""
fi

# Start training in detached screen session
SCREEN_NAME="train_phil_poc"
cd code
screen -dmS "$SCREEN_NAME" bash -c "source ../../../venv/bin/activate && python3 -u train.py --clean-start > ../training.log 2>&1"

echo "✓ Training started in screen session: $SCREEN_NAME"
echo "  Log: experiments/BDH_Philosophy_Conversational_POC/training.log"
echo ""
echo "Monitor training:"
echo "  screen -r $SCREEN_NAME              # Attach to screen session"
echo "  tail -f ../training.log             # Watch logs"
echo ""
echo "Launch unified dashboard (from BDH root):"
echo "  cd /home/todd/olympus/models/BDH"
echo "  python3 -m src.utils.dashboard.app --port 8080"
echo "  # Access at: http://localhost:8080"
echo ""
echo "Stop training:"
echo "  screen -S $SCREEN_NAME -X quit      # Kill screen session"
echo ""
echo "List all training sessions:"
echo "  screen -ls"
echo ""
echo "========================================================================"
echo "Expected milestones:"
echo "  Iter 1,000 (~5 min):  Loss decreasing from ~6.0"
echo "  Iter 5,000 (~25 min): Loss < 2.0, specialization starting"
echo "  Iter 15,000 (~1.5h):  CRITICAL - should NOT plateau (unlike pedagogy)"
echo "  Iter 30,000 (~3h):    Stable iteration patterns emerged"
echo "  Iter 58,593 (~5h):    COMPLETE - full evaluation"
echo "========================================================================"
