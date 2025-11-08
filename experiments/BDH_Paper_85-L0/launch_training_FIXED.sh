#!/usr/bin/env bash
#
# BDH_Paper_85-L0 Training Launch Script (FIXED - Global Top-K)
#
# CRITICAL: Uses FIXED topk_constraint.py with GLOBAL top-85 selection
# Previous runs used per-head distribution (80 neurons instead of 85)
#
# Launch with proper screen backgrounding for SSH resilience
#

set -e  # Exit on error

cd "$(dirname "$0")"

echo "========================================================================"
echo "BDH PAPER 85-L0 EXPERIMENT (FIXED - GLOBAL TOP-K)"
echo "========================================================================"
echo ""
echo "FIX APPLIED: Global top-85 constraint (not per-head distribution)"
echo "Previous bug: 85 primitives → 80 neurons (8 per head × 10 heads)"
echo "Fixed behavior: 85 primitives → 85 neurons (global selection)"
echo ""
echo "Hypothesis: With global top-k, model achieves 1:1 primitive mapping"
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
SCREEN_NAME="train_85-L0-FIXED"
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
screen -dmS "$SCREEN_NAME" bash -c "source ../../../venv/bin/activate && python3 -u train.py --clean-start > ../training.log 2>&1"

sleep 2  # Give it time to start

# Check if screen session is running
if screen -list | grep -q "$SCREEN_NAME"; then
    echo "✅ Training started successfully"
    echo ""
    echo "Screen session: $SCREEN_NAME"
    echo "Log file: experiments/BDH_Paper_85-L0/training.log"
    echo ""
    echo "Commands:"
    echo "  Monitor:  tail -f experiments/BDH_Paper_85-L0/training.log"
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
