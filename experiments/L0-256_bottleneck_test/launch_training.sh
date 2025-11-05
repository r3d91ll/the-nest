#!/bin/bash
#
# Launch Layer 0 Bottleneck Experiment Training
#
# Trains BDH model with Layer 0 constrained to top-k 256 neurons.
# Tests hypothesis: Does bottleneck force learning of better primitives?

cd "$(dirname "$0")"

# Activate venv (go up to BDH root: ../)
source ../../venv/bin/activate

echo "========================================================================"
echo "LAYER 0 BOTTLENECK EXPERIMENT - TRAINING"
echo "========================================================================"
echo ""
echo "Experiment: L0-256_bottleneck_test"
echo "Condition: Layer 0 constrained to top-k 256 neurons"
echo "Control: pedagogical_curriculum_control (no constraint)"
echo ""
echo "Architecture: 12 layers × 256D × 4 heads (~50.6M parameters)"
echo "Layer 0: TOP-K 256 neuron constraint (bottleneck)"
echo "Layers 1-11: Unconstrained (full activation)"
echo ""
echo "Curriculum (same as control):"
echo "  Level 1: 18,343 iterations (syllables)"
echo "  Level 2: 200 iterations (words + symbols + math)"
echo "  Level 3: 20 iterations (high school reading)"
echo "  Level 4: 20 iterations (undergraduate reading)"
echo "  Level 5: 40 iterations (advanced reading)"
echo ""
echo "Total: 18,623 iterations per cycle"
echo "Stop condition: Stable convergence (loss Δ < 5%, CV < 2%)"
echo ""
echo "========================================================================"
echo ""

# Start training
cd code
python3 train.py "$@"
