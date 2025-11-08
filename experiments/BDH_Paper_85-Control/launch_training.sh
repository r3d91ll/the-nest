#!/bin/bash
#
# Launch BDH_Paper_85-Control training
#
# CONTROL EXPERIMENT: Unconstrained Layer 0 (baseline)
# Tests whether 85 core English primitives diffuse across thousands of neurons
# without architectural constraint.
#
# Compare to: BDH_Paper_85-L0 (top-k=85 constraint)
#
set -e

cd "$(dirname "$0")"

echo "========================================================================"
echo "BDH_Paper_85-Control - Training Launch"
echo "========================================================================"
echo ""
echo "Experiment: 85 Core English Primitives (UNCONSTRAINED BASELINE)"
echo "Architecture: 12 layers × 1140D × 10 heads = 499.6M params"
echo "Layer 0 constraint: NONE (control)"
echo ""
echo "Curriculum: 85-primitive tight (20K iterations, 8 phases)"
echo "Expected Layer 0 behavior: Diffuse activation across 1,000-5,000 neurons"
echo ""
echo "Compare to: BDH_Paper_85-L0 (top-k=85 treatment)"
echo ""
echo "========================================================================"
echo ""

# Activate venv
source ../../venv/bin/activate

# Start training in background
cd code
nohup python3 -u train.py --clean-start > ../training.log 2>&1 &
TRAIN_PID=$!

echo "✓ Training started"
echo "  PID: $TRAIN_PID"
echo "  Log: experiments/BDH_Paper_85-Control/training.log"
echo ""
echo "Monitor training:"
echo "  tail -f experiments/BDH_Paper_85-Control/training.log"
echo ""
echo "Launch unified dashboard (from BDH root):"
echo "  python3 -m src.utils.dashboard.app --port 8080"
echo "  # Access at: http://localhost:8080"
echo ""
echo "Stop training:"
echo "  kill $TRAIN_PID"
echo ""
echo "========================================================================"
