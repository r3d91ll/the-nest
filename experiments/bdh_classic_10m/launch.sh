#!/bin/bash
# Launch BDH Classic Training
# Reference: Mirrors original pathwaycom/bdh setup

cd "$(dirname "$0")/.."
source ../../venv/bin/activate

echo "========================================================================"
echo "BDH Classic - 10M Parameter Reference Experiment"
echo "========================================================================"
echo ""
echo "Configuration:"
echo "  Model: 6 layers, 192D, 4 heads, byte-level (vocab=256)"
echo "  Dataset: Tiny Shakespeare (~1.1MB)"
echo "  Training: 3000 iterations, batch=32, lr=1e-3"
echo ""
echo "========================================================================"
echo ""

python code/train.py "$@"
