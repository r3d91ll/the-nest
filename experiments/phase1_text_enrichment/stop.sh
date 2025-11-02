#!/bin/bash
# Stop Liberal Education Curriculum Experiment

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PID_FILE="$PROJECT_ROOT/experiment.pids"

echo "================================================================================"
echo "STOPPING LIBERAL EDUCATION EXPERIMENT"
echo "================================================================================"

if [ ! -f "$PID_FILE" ]; then
    echo "⚠️  No PID file found at: $PID_FILE"
    echo "Attempting to find and kill processes manually..."

    # Try to find dashboard process
    DASHBOARD_PID=$(ps aux | grep "python.*live_dashboard.py" | grep -v grep | awk '{print $2}')
    if [ -n "$DASHBOARD_PID" ]; then
        echo "Found dashboard PID: $DASHBOARD_PID"
        kill $DASHBOARD_PID
        echo "  ✅ Dashboard stopped"
    else
        echo "  ℹ️  Dashboard not running"
    fi

    # Try to find training process
    TRAINING_PID=$(ps aux | grep "python.*train_liberal_education.py" | grep -v grep | awk '{print $2}')
    if [ -n "$TRAINING_PID" ]; then
        echo "Found training PID: $TRAINING_PID"
        kill $TRAINING_PID
        echo "  ✅ Training stopped"
    else
        echo "  ℹ️  Training not running"
    fi

    exit 0
fi

# Load PIDs from file
source "$PID_FILE"

echo "Dashboard PID: $DASHBOARD_PID"
echo "Training PID:  $TRAINING_PID"
echo ""

# Stop dashboard
if ps -p $DASHBOARD_PID > /dev/null 2>&1; then
    echo "🛑 Stopping dashboard (PID: $DASHBOARD_PID)..."
    kill $DASHBOARD_PID
    sleep 1
    if ps -p $DASHBOARD_PID > /dev/null 2>&1; then
        echo "  ⚠️  Dashboard didn't stop gracefully, forcing..."
        kill -9 $DASHBOARD_PID
    fi
    echo "  ✅ Dashboard stopped"
else
    echo "  ℹ️  Dashboard not running (PID $DASHBOARD_PID)"
fi

# Stop training
if ps -p $TRAINING_PID > /dev/null 2>&1; then
    echo "🛑 Stopping training (PID: $TRAINING_PID)..."
    kill $TRAINING_PID
    sleep 1
    if ps -p $TRAINING_PID > /dev/null 2>&1; then
        echo "  ⚠️  Training didn't stop gracefully, forcing..."
        kill -9 $TRAINING_PID
    fi
    echo "  ✅ Training stopped"
else
    echo "  ℹ️  Training not running (PID $TRAINING_PID)"
fi

# Remove PID file
rm -f "$PID_FILE"

echo ""
echo "================================================================================"
echo "✅ EXPERIMENT STOPPED"
echo "================================================================================"
echo ""
echo "Training output saved to:"
echo "  $PROJECT_ROOT/training.log"
echo ""
echo "Dashboard output saved to:"
echo "  $PROJECT_ROOT/dashboard.log"
echo ""
echo "Metrics saved to:"
echo "  $PROJECT_ROOT/metrics.jsonl"
echo ""
echo "To restart the experiment:"
echo "  ./launch.sh"
echo ""
