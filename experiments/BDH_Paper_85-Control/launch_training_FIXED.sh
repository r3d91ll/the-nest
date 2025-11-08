#!/usr/bin/env bash
#
# BDH_Paper_85-Control Training Launch Script (FIXED)
#
# Control experiment (NO Layer 0 constraint)
# Comparison baseline for global top-k experiment
#
# Launch with proper screen backgrounding for SSH resilience
#

set -e  # Exit on error

cd "$(dirname "$0")"

echo "========================================================================"
echo "BDH PAPER 85-CONTROL EXPERIMENT (NO CONSTRAINT)"
echo "========================================================================"
echo ""
echo "Control: NO top-k constraint on Layer 0"
echo "Comparison baseline for BDH_Paper_85-L0 (global top-85)"
echo ""
echo "Hypothesis: Control learns faster but with distributed representations"
echo "Stop condition: 95% convergence or 20,000 iterations"
echo ""
echo "========================================================================"
echo ""

# Check if screen is available
if ! command -v screen &> /dev/null; then
    echo "❌ ERROR: screen not installed"
    echo "   Install with: sudo apt-get install screen"
    exit 1
fi

# Activate virtual environment
source ../../venv/bin/activate

# Check if training is already running
SCREEN_NAME="train_85-Control"
if screen -list | grep -q "$SCREEN_NAME"; then
    echo "⚠️  WARNING: Training already running in screen session '$SCREEN_NAME'"
    echo ""
    echo "To view: screen -r $SCREEN_NAME"
    echo "To kill: screen -S $SCREEN_NAME -X quit"
    echo ""
    read -p "Kill existing session and restart? (y/N): " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        screen -S "$SCREEN_NAME" -X quit
        echo "✓ Killed existing session"
    else
        echo "Aborted"
        exit 1
    fi
fi

# Start training in detached screen session
echo "Starting training in screen session '$SCREEN_NAME'..."
echo ""

cd code
screen -dmS "$SCREEN_NAME" bash -c "source ../../../venv/bin/activate && CUDA_VISIBLE_DEVICES=1 python3 -u train.py --clean-start > ../training.log 2>&1"

sleep 2  # Give it time to start

# Check if screen session is running
if screen -list | grep -q "$SCREEN_NAME"; then
    echo "✅ Training started successfully"
    echo ""
    echo "Screen session: $SCREEN_NAME"
    echo "Log file: experiments/BDH_Paper_85-Control/training.log"
    echo ""
    echo "Commands:"
    echo "  Monitor:  tail -f experiments/BDH_Paper_85-Control/training.log"
    echo "  Attach:   screen -r $SCREEN_NAME"
    echo "  Detach:   Ctrl+A then D (while attached)"
    echo "  Kill:     screen -S $SCREEN_NAME -X quit"
    echo ""
    echo "Dashboard (from BDH root):"
    echo "  python3 -m src.utils.dashboard.app --port 8080"
    echo "  http://localhost:8080"
    echo ""
    echo "========================================================================"
else
    echo "❌ ERROR: Screen session failed to start"
    echo "   Check training.log for errors"
    exit 1
fi
