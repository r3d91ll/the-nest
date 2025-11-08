#!/bin/bash
# Launch Progressive Layer-by-Layer Training - 85-Char Constrained
# Layer 0 constrained to top-85 activations (core English primitives)

cd "$(dirname "$0")"
source ../../venv/bin/activate

echo "========================================================================"
echo "BDH Progressive 85-L0 - Layer-by-Layer Training"
echo "========================================================================"
echo ""
echo "Architecture: 12 layers × 1200D × 8 heads"
echo "Layer 0 constraint: top-85 activations (core English primitives)"
echo ""
echo "Training protocol:"
echo "  - Phase 1 (3K iter): Layer 0 only - character recognition"
echo "  - Phase 2 (3K iter): Layer 1 only - syllable composition"
echo "  - Phase 3 (2K iter): Layer 2 only - word formation"
echo "  - Phase 4 (2K iter): Layers 0+1+2 - compositional integration"
echo ""
echo "Cycle options:"
echo "  --cycles 2   = 20,000 iterations (quick comparison)"
echo "  --cycles 10  = 100,000 iterations (full training) [default]"
echo ""
echo "========================================================================"
echo ""

# Check for command-line arguments
if [ "$1" == "--cycles" ]; then
    CYCLES_ARG="--cycles $2"
    echo "⚠️  Running $2 cycles ($(($2 * 10000)) iterations)"
    echo ""
else
    CYCLES_ARG=""
    echo "Running default 10 cycles (100,000 iterations)"
    echo ""
fi

# Start training in background on GPU 0
cd code
CUDA_VISIBLE_DEVICES=0 nohup python3 -u train_progressive.py --clean-start $CYCLES_ARG > ../training.log 2>&1 &
TRAIN_PID=$!

cd ..

echo "✓ Training started on GPU 0"
echo "  PID: $TRAIN_PID"
echo "  Log: experiments/BDH_Progressive_85-L0/training.log"
echo ""
echo "Monitor training:"
echo "  tail -f experiments/BDH_Progressive_85-L0/training.log"
echo ""
echo "Launch unified dashboard (from BDH root):"
echo "  python3 -m src.utils.dashboard.app --port 8080"
echo "  # Access at: http://localhost:8080"
echo ""
echo "Stop training:"
echo "  kill $TRAIN_PID"
echo ""
echo "========================================================================"
