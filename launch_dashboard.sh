#!/bin/bash
# Launch BDH Dashboard with Inference Support
# Usage: ./launch_dashboard.sh [PORT]

PORT=${1:-8080}

cd "$(dirname "$0")"
source venv/bin/activate

echo "========================================================================"
echo "LAUNCHING BDH DASHBOARD"
echo "========================================================================"
echo ""
echo "Features:"
echo "  • Experiment Gallery & Monitoring"
echo "  • Model Inference & Chat (NEW!)"
echo "  • Dataset & Pedagogy Management"
echo "  • Experiment Creation Wizard"
echo ""
echo "Dashboard URL: http://localhost:$PORT"
echo "Inference Page: http://localhost:$PORT/inference"
echo ""
echo "Press Ctrl+C to stop"
echo "========================================================================"
echo ""

python -m src.utils.dashboard.app --port "$PORT"
