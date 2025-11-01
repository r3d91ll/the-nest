#!/bin/bash
# BDH Experiment Dashboard Launcher
# Usage:
#   ./run_dashboard.sh           # Start on default port 8051
#   ./run_dashboard.sh 8080      # Start on custom port

cd "$(dirname "$0")/code"

# Activate virtualenv
source ../../../venv/bin/activate

# Get port from argument or use default
PORT=${1:-8051}

# Kill any existing dashboard on this port
pkill -f "dashboard.py.*--port $PORT" 2>/dev/null

# Launch dashboard
echo "========================================================================"
echo "🚀 Launching BDH Experiment Dashboard on port $PORT"
echo "========================================================================"
echo ""

if [ "$2" == "--background" ]; then
    nohup python dashboard.py --port $PORT > ../dashboard.log 2>&1 &
    PID=$!
    echo "✓ Dashboard running in background (PID: $PID)"
    echo "  Log: tail -f ../dashboard.log"
    echo "  Stop: kill $PID"
    echo ""
else
    python dashboard.py --port $PORT
fi
