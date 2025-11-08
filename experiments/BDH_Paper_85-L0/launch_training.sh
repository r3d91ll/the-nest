#!/bin/bash
#
# Launch BDH_Paper_85-L0 training
#
# TREATMENT EXPERIMENT: Layer 0 constrained to top-k=85
# Tests whether 85 core English primitives achieve 95-100% utilization
# with tight architectural constraint.
#
# Compare to: BDH_Paper_85-Control (unconstrained baseline)
#
set -e

cd "$(dirname "$0")"

echo "========================================================================"
echo "BDH_Paper_85-L0 - Training Launch"
echo "========================================================================"
echo ""
echo "Experiment: 85 Core English Primitives (CONSTRAINED TREATMENT)"
echo "Architecture: 12 layers × 1140D × 10 heads = 499.6M params"
echo "Layer 0 constraint: top-k=85 (85 core English primitives)"
echo ""
echo "Curriculum: 85-primitive tight (20K iterations, 8 phases)"
echo "Expected Layer 0 utilization: 95-100% (80-85/85 active neurons)"
echo ""
echo "Hypothesis: Constraint forces clean primitive formation"
echo "Compare to: BDH_Paper_85-Control (unconstrained)"
echo ""
echo "========================================================================"
echo ""

# Activate venv
source ../../venv/bin/activate

# Start training in background on GPU 1
cd code
CUDA_VISIBLE_DEVICES=1 nohup python3 -u train.py --clean-start > ../training.log 2>&1 &
TRAIN_PID=$!

echo "✓ Training started"
echo "  PID: $TRAIN_PID"
echo "  Log: experiments/BDH_Paper_85-L0/training.log"
echo ""
echo "Monitor training:"
echo "  tail -f experiments/BDH_Paper_85-L0/training.log"
echo ""
echo "Launch unified dashboard (from BDH root):"
echo "  python3 -m src.utils.dashboard.app --port 8080"
echo "  # Access at: http://localhost:8080"
echo ""
echo "Stop training:"
echo "  kill $TRAIN_PID"
echo ""
echo "========================================================================"
