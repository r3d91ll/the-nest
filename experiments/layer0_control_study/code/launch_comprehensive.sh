#!/bin/bash
# Layer 0 Control Study - Comprehensive Curriculum
# Launches both baseline and 256-limited experiments in parallel

cd "$(dirname "$0")"
source ../../../venv/bin/activate

# Configuration
ITERATION_ORDER="../../training-datasets/comprehensive_iteration_order.json"
MAX_ITERS=100000
BATCH_SIZE=1
LR=3e-4

echo "========================================================================"
echo "Layer 0 Control Study - Comprehensive Curriculum"
echo "========================================================================"
echo ""
echo "Dataset: bdh_comprehensive_curriculum (67,575 samples, 50.11 MB)"
echo "Convergence target: 95%"
echo "Checkpoints: Every 1000 iterations"
echo ""
echo "Experiments:"
echo "  1. Baseline (no constraint)     -> layer0_case_study_baseline"
echo "  2. 256 Limited (random top-k)   -> layer0_case_study_256Limited"
echo ""
echo "========================================================================"
echo ""

# Clean start - remove old runs
echo "Cleaning old experiment directories..."
rm -rf ../runs/layer0_case_study_baseline
rm -rf ../runs/layer0_case_study_256Limited
echo "✓ Cleanup complete"
echo ""

# Launch baseline (no constraint) on GPU 0
echo "Launching BASELINE experiment (GPU 0)..."
nohup python -u train.py \
    --strategy none \
    --device-id 0 \
    --iteration-order-file "$ITERATION_ORDER" \
    --max-iters $MAX_ITERS \
    --batch-size $BATCH_SIZE \
    --lr $LR \
    --checkpoint-interval 1000 \
    --clean-start \
    > ../runs/layer0_case_study_baseline.log 2>&1 &

BASELINE_PID=$!
echo "  PID: $BASELINE_PID"
echo "  Log: experiments/layer0_control_study/runs/layer0_case_study_baseline.log"
echo ""

# Launch 256 Limited (random top-k) on GPU 1
echo "Launching 256 LIMITED experiment (GPU 1)..."
nohup python -u train.py \
    --strategy random \
    --device-id 1 \
    --iteration-order-file "$ITERATION_ORDER" \
    --max-iters $MAX_ITERS \
    --batch-size $BATCH_SIZE \
    --lr $LR \
    --checkpoint-interval 1000 \
    --clean-start \
    > ../runs/layer0_case_study_256Limited.log 2>&1 &

LIMITED_PID=$!
echo "  PID: $LIMITED_PID"
echo "  Log: experiments/layer0_control_study/runs/layer0_case_study_256Limited.log"
echo ""

echo "========================================================================"
echo "Both experiments launched!"
echo "========================================================================"
echo ""
echo "Training PIDs: $BASELINE_PID (baseline), $LIMITED_PID (256 limited)"
echo ""
echo "Monitor training:"
echo "  tail -f experiments/layer0_control_study/runs/layer0_case_study_baseline.log"
echo "  tail -f experiments/layer0_control_study/runs/layer0_case_study_256Limited.log"
echo ""
echo "Watch GPUs:"
echo "  watch -n 1 nvidia-smi"
echo ""
echo "Launch dashboards SEPARATELY (after ~480 seconds for metrics files):"
echo "  cd /home/todd/olympus/models/BDH"
echo "  python -m src.utils.dashboard.live_monitor --experiment layer0_control_study/runs/layer0_case_study_baseline --port 8054"
echo "  python -m src.utils.dashboard.live_monitor --experiment layer0_control_study/runs/layer0_case_study_256Limited --port 8055"
echo ""
