#!/bin/bash
#
# Phase 3: Text-Only Control Launch Script
#
# Launches:
# 1. Live monitoring dashboard (port 8053)
# 2. Training script (Phase 3a or 3b)
#
# Usage:
#   ./launch_phase3.sh              # Launch Phase 3a (90% convergence)
#   ./launch_phase3.sh --phase 3b   # Launch Phase 3b (grokking)
#   ./launch_phase3.sh --resume path/to/checkpoint.pt
#

set -e  # Exit on error

# Get script directory
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$SCRIPT_DIR/.."
BDH_ROOT="$SCRIPT_DIR/../../.."

# Parse arguments
PHASE="3a"
RESUME=""
RUN_NAME=""
DASHBOARD_PORT="8053"

while [[ $# -gt 0 ]]; do
    case $1 in
        --phase)
            PHASE="$2"
            shift 2
            ;;
        --resume)
            RESUME="$2"
            shift 2
            ;;
        --run-name)
            RUN_NAME="$2"
            shift 2
            ;;
        --port)
            DASHBOARD_PORT="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--phase 3a|3b] [--resume PATH] [--run-name NAME] [--port PORT]"
            exit 1
            ;;
    esac
done

echo "========================================================================"
echo "PHASE 3: TEXT-ONLY CONTROL WITH CURRICULUM CYCLING"
echo "========================================================================"
echo "Phase: $PHASE"
echo "Dashboard port: $DASHBOARD_PORT"
if [ -n "$RESUME" ]; then
    echo "Resuming from: $RESUME"
fi
if [ -n "$RUN_NAME" ]; then
    echo "Run name: $RUN_NAME"
fi
echo "========================================================================"
echo ""

# Activate virtual environment
cd "$BDH_ROOT"
source venv/bin/activate

# Start dashboard in background
echo "🖥️  Starting dashboard on port $DASHBOARD_PORT..."

# Determine run directory for dashboard
if [ -n "$RESUME" ]; then
    # Extract run directory from checkpoint path
    RUN_DIR=$(dirname $(dirname "$RESUME"))
    echo "   Dashboard monitoring: $RUN_DIR"
elif [ -n "$RUN_NAME" ]; then
    RUN_DIR="$PROJECT_ROOT/runs/$RUN_NAME"
    echo "   Dashboard will monitor: $RUN_DIR"
else
    # Dashboard will auto-detect once training starts
    echo "   Dashboard will auto-detect run directory"
    RUN_DIR=""
fi

# Launch dashboard
if [ -n "$RUN_DIR" ]; then
    nohup python -u -m src.utils.dashboard.live_monitor \
        --experiment "phase3_text_only_control/runs/$(basename $RUN_DIR)" \
        --port "$DASHBOARD_PORT" \
        > /tmp/phase3_dashboard.log 2>&1 &
    DASH_PID=$!
else
    # Use auto-discovery mode - dashboard will find latest experiment
    echo "   Dashboard will auto-discover latest experiment"
    nohup python -u -m src.utils.dashboard.live_monitor \
        --auto \
        --port "$DASHBOARD_PORT" \
        > /tmp/phase3_dashboard.log 2>&1 &
    DASH_PID=$!
fi
sleep 3

# Check if dashboard started
if ps -p $DASH_PID > /dev/null 2>&1; then
    echo "   ✅ Dashboard running (PID: $DASH_PID)"
    echo "   🌐 URL: http://localhost:$DASHBOARD_PORT"
else
    echo "   ⚠️  Dashboard may have failed to start"
    echo "   Check logs: tail -f /tmp/phase3_dashboard.log"
fi

echo ""
echo "========================================================================"
echo "TRAINING"
echo "========================================================================"

# Build training command
cd "$SCRIPT_DIR"
TRAIN_CMD="python -u train_phase3.py --phase $PHASE"

if [ -n "$RESUME" ]; then
    TRAIN_CMD="$TRAIN_CMD --resume $RESUME"
fi

if [ -n "$RUN_NAME" ]; then
    TRAIN_CMD="$TRAIN_CMD --run-name $RUN_NAME"
fi

echo "Running: $TRAIN_CMD"
echo ""

# Run training (foreground)
$TRAIN_CMD

echo ""
echo "========================================================================"
echo "TRAINING COMPLETE"
echo "========================================================================"
echo "Dashboard still running at: http://localhost:$DASHBOARD_PORT"
echo "Dashboard PID: $DASH_PID"
echo ""
echo "To stop dashboard:"
echo "  kill $DASH_PID"
echo ""
echo "To view dashboard logs:"
echo "  tail -f /tmp/phase3_dashboard.log"
echo "========================================================================"
