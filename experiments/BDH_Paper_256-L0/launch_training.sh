#!/bin/bash
# Launch BDH_Paper_256-L0 Training on GPU 1
# Layer 0 Top-K Bottleneck Experiment

cd "$(dirname "$0")"

echo "========================================================================"
echo "BDH_Paper_256-L0: Layer 0 Top-K Bottleneck Experiment"
echo "========================================================================"
echo ""
echo "Hypothesis: Constraining Layer 0 to 256 neurons will force primitive"
echo "            formation, leading to faster convergence and lower loss."
echo ""
echo "Control: BDH_Paper_500M (GPU 0, unconstrained)"
echo "Treatment: This experiment (GPU 1, top-k=256)"
echo ""
echo "========================================================================"
echo ""

# Activate virtual environment
source ../../venv/bin/activate

# Launch training on GPU 1
cd code
echo "Starting training on GPU 1 (cuda:1)..."
echo ""
nohup python3 -u train.py \
    --clean-start \
    --device cuda:1 \
    --max-iters 100000 \
    --lr 0.0001 \
    > ../training.log 2>&1 &

TRAIN_PID=$!

echo "✓ Training launched"
echo "  PID: $TRAIN_PID"
echo "  GPU: cuda:1"
echo "  Log: experiments/BDH_Paper_256-L0/training.log"
echo ""
echo "Monitor training:"
echo "  tail -f ../training.log"
echo ""
echo "Launch unified dashboard (from BDH root):"
echo "  cd /home/todd/olympus/models/BDH"
echo "  python3 -m src.utils.dashboard.app --port 8080"
echo "  # Access at: http://localhost:8080"
echo ""
echo "Stop training:"
echo "  kill $TRAIN_PID"
echo ""
echo "========================================================================"
