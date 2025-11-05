#!/bin/bash
#
# Launch Pedagogical Curriculum Control Training ONLY
#
# This script ONLY launches training. To monitor:
# - Use the centralized dashboard at src/utils/dashboard/live_monitor.py
# - Or browse all experiments with src/utils/dashboard/gallery.py

cd "$(dirname "$0")"

# Activate venv (go up to BDH root: ../../)
source ../../venv/bin/activate

echo "========================================================================"
echo "PEDAGOGICAL CURRICULUM CONTROL - TRAINING"
echo "========================================================================"
echo ""
echo "Experiment: Hierarchical curriculum training (no layer 0 constraint)"
echo "Curriculum:"
echo "  Level 1: 18,343 iterations (syllables)"
echo "  Level 2: 200 iterations (words + symbols + math)"
echo "  Level 3: 20 iterations (high school reading)"
echo "  Level 4: 20 iterations (undergraduate reading)"
echo "  Level 5: 40 iterations (advanced reading)"
echo ""
echo "Total: 18,623 iterations per cycle"
echo "Stop condition: 95% convergence (loss change < 5%)"
echo ""
echo "========================================================================"
echo ""

# Start training in background
cd code
nohup python3 -u train.py > ../training.log 2>&1 &
TRAIN_PID=$!

echo "✓ Training started"
echo "  PID: $TRAIN_PID"
echo "  Log: experiments/pedagogical_curriculum_control/training.log"
echo ""
echo "Monitor training:"
echo "  tail -f experiments/pedagogical_curriculum_control/training.log"
echo ""
echo "Launch dashboard to monitor (from BDH root):"
echo "  # Auto-detect most recent run:"
echo "  python -m src.utils.dashboard.live_monitor --auto --port 8050"
echo ""
echo "  # Or specify run explicitly:"
echo "  python -m src.utils.dashboard.live_monitor \\"
echo "    --experiment experiments/pedagogical_curriculum_control/runs/RUN_NAME \\"
echo "    --port 8050"
echo ""
echo "Browse all experiments:"
echo "  python -m src.utils.dashboard.gallery --port 8051"
echo ""
echo "Stop training:"
echo "  kill $TRAIN_PID"
echo ""
echo "========================================================================"
