#!/bin/bash
# Launch Liberal Education training with live dashboard monitoring

set -e

cd "$(dirname "$0")"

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
nohup python -u train_liberal_education.py > ../training.log 2>&1 &
TRAIN_PID=$!
echo "   ✓ Training PID: $TRAIN_PID"

# Wait for training to create run directory and metrics file
echo "   Waiting for run directory..."
sleep 3

echo ""
echo "2. Starting live monitor dashboard with 3D visualization..."
cd ../../../dashboard

# Find the latest run directory (with retries)
LATEST_RUN=""
for i in {1..10}; do
    LATEST_RUN=$(ls -td ../experiments/phase1_text_enrichment/runs/liberal_education_* 2>/dev/null | head -1 | xargs basename 2>/dev/null)
    if [ -n "$LATEST_RUN" ]; then
        break
    fi
    echo "   Waiting for run directory to be created... ($i/10)"
    sleep 1
done

if [ -z "$LATEST_RUN" ]; then
    echo "   ⚠️  No run directory found yet, using --auto"
    nohup python live_monitor.py --auto --port 8050 > ../experiments/phase1_text_enrichment/dashboard.log 2>&1 &
else
    echo "   ✓ Found run: $LATEST_RUN"
    nohup python live_monitor.py --experiment "phase1_text_enrichment/runs/$LATEST_RUN" --port 8050 > ../experiments/phase1_text_enrichment/dashboard.log 2>&1 &
fi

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
