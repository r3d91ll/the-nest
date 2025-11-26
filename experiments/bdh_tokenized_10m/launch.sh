#!/bin/bash
# Launch BDH Tokenized Training
# Evaluates BPE tokenization vs byte-level encoding

cd "$(dirname "$0")/.."
source ../../venv/bin/activate

echo "========================================================================"
echo "BDH Tokenized - 10M Parameter BPE Experiment"
echo "========================================================================"
echo ""
echo "Configuration:"
echo "  Model: 6 layers, 128D, 4 heads, BPE (vocab=32000)"
echo "  Dataset: Tiny Shakespeare (~1.1MB -> ~280K tokens)"
echo "  Training: 3000 iterations, batch=32, lr=1e-3"
echo ""
echo "========================================================================"
echo ""

python code/train.py "$@"
