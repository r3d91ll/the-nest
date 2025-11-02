#!/bin/bash
# Launch Liberal Education training with live dashboard monitoring
#
# Usage:
#   ./launch_with_dashboard.sh              # Resume from checkpoint if exists
#   ./launch_with_dashboard.sh --clean      # Fresh start, delete old artifacts

set -e

cd "$(dirname "$0")"

# Parse arguments
CLEAN_START=""
if [ "$1" == "--clean" ] || [ "$1" == "--clean-start" ]; then
    CLEAN_START="--clean-start"
    echo "🗑️  CLEAN START MODE - Will delete old checkpoints/metrics"
fi

echo "================================"
echo "LIBERAL EDUCATION WITH DASHBOARD"
echo "================================"

# Activate virtual environment
source ../../venv/bin/activate

# Clean up any existing processes
pkill -f "train_liberal_education.py" 2>/dev/null || true
pkill -f "live_monitor.py.*phase1_text_enrichment" 2>/dev/null || true

echo ""
echo "1. Starting training..."
cd code
nohup python -u train_liberal_education.py $CLEAN_START > ../training.log 2>&1 &
TRAIN_PID=$!
echo "   ✓ Training PID: $TRAIN_PID"

# Wait for training to create run directory and metrics file
echo "   Waiting for run directory..."
sleep 3

echo ""
echo "2. Starting live monitor dashboard with 3D visualization..."
cd ../../../dashboard

# Use fixed directory name (no timestamp mess!)
RUN_DIR="liberal_education"
echo "   ✓ Using fixed run directory: $RUN_DIR"

# Wait for metrics file to be created
for i in {1..10}; do
    if [ -f "../experiments/phase1_text_enrichment/runs/$RUN_DIR/metrics.jsonl" ]; then
        break
    fi
    echo "   Waiting for metrics file... ($i/10)"
    sleep 1
done

nohup python live_monitor.py --experiment "phase1_text_enrichment/runs/$RUN_DIR" --port 8050 > ../experiments/phase1_text_enrichment/dashboard.log 2>&1 &

DASH_PID=$!
echo "   ✓ Dashboard PID: $DASH_PID"

cd ../experiments/phase1_text_enrichment

echo ""
echo "================================"
echo "LAUNCHED SUCCESSFULLY"
echo "================================"
echo "Training PID:  $TRAIN_PID"
echo "Dashboard PID: $DASH_PID"
echo ""
echo "📊 Live Monitor with 3D Visualization: http://localhost:8050"
echo ""
echo "📑 Available Tabs:"
echo "   - Training Metrics: Real-time loss, GPU, cross-modal alignment"
echo "   - 3D Architecture: Interactive 6-layer model structure"
echo "   - Live Activations: Type text to see activations in 3D"
echo "   - Attention Flow: Multi-head attention visualization"
echo "   - Neuron Details: Explore individual neurons"
echo ""
echo "📁 Gallery: http://localhost:8051 (run separately: cd ../../dashboard && python gallery.py)"
echo ""
echo "📝 Training log:   tail -f training.log"
echo "📝 Dashboard log:  tail -f dashboard.log"
echo ""
echo "To stop:"
echo "  kill $TRAIN_PID $DASH_PID"
echo "================================"

# Show initial training output
sleep 3
echo ""
echo "Initial training output:"
tail -30 training.log
