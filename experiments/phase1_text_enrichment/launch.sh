#!/bin/bash
# Launch Liberal Education Curriculum Experiment
# Starts both live dashboard and training in parallel

set -e

PROJECT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
VENV_PATH="/home/todd/olympus/models/BDH/venv"

echo "================================================================================"
echo "LIBERAL EDUCATION CURRICULUM - LAUNCH SCRIPT"
echo "================================================================================"
echo "Project root: $PROJECT_ROOT"
echo "Virtual env: $VENV_PATH"
echo ""

# Check if virtual environment exists
if [ ! -d "$VENV_PATH" ]; then
    echo "❌ Virtual environment not found at: $VENV_PATH"
    echo "Please create it first with:"
    echo "  python3 -m venv $VENV_PATH"
    echo "  source $VENV_PATH/bin/activate"
    echo "  pip install torch numpy pillow dash plotly psutil librosa tqdm"
    exit 1
fi

# Activate virtual environment
echo "📦 Activating virtual environment..."
source "$VENV_PATH/bin/activate"

# Check dependencies
echo "🔍 Checking dependencies..."
python3 -c "import torch; import dash; import plotly; import psutil; import librosa" 2>/dev/null
if [ $? -ne 0 ]; then
    echo "❌ Missing dependencies. Installing..."
    pip install torch numpy pillow dash plotly psutil librosa tqdm
fi

# Create runs directory
mkdir -p "$PROJECT_ROOT/runs"

# Clear old metrics file
METRICS_FILE="$PROJECT_ROOT/metrics.jsonl"
if [ -f "$METRICS_FILE" ]; then
    echo "🗑️  Clearing old metrics file..."
    rm "$METRICS_FILE"
fi

# Launch dashboard in background
echo ""
echo "🌐 Launching live dashboard on http://localhost:8051..."
cd "$PROJECT_ROOT/code"
nohup python -u live_dashboard.py > "$PROJECT_ROOT/dashboard.log" 2>&1 &
DASHBOARD_PID=$!
echo "  Dashboard PID: $DASHBOARD_PID"
echo "  Dashboard log: $PROJECT_ROOT/dashboard.log"

# Wait for dashboard to start
sleep 3

# Check if dashboard started successfully
if ! ps -p $DASHBOARD_PID > /dev/null; then
    echo "❌ Dashboard failed to start. Check log:"
    tail -20 "$PROJECT_ROOT/dashboard.log"
    exit 1
fi

echo "  ✅ Dashboard running"

# Launch training in background
echo ""
echo "🧠 Launching training..."
nohup python -u train_liberal_education.py > "$PROJECT_ROOT/training.log" 2>&1 &
TRAINING_PID=$!
echo "  Training PID: $TRAINING_PID"
echo "  Training log: $PROJECT_ROOT/training.log"

# Wait for training to initialize
sleep 5

# Check if training started successfully
if ! ps -p $TRAINING_PID > /dev/null; then
    echo "❌ Training failed to start. Check log:"
    tail -30 "$PROJECT_ROOT/training.log"
    echo ""
    echo "Stopping dashboard..."
    kill $DASHBOARD_PID 2>/dev/null
    exit 1
fi

echo "  ✅ Training running"

# Save PIDs for later management
PID_FILE="$PROJECT_ROOT/experiment.pids"
echo "DASHBOARD_PID=$DASHBOARD_PID" > "$PID_FILE"
echo "TRAINING_PID=$TRAINING_PID" >> "$PID_FILE"

echo ""
echo "================================================================================"
echo "✅ EXPERIMENT LAUNCHED SUCCESSFULLY"
echo "================================================================================"
echo ""
echo "🌐 Live Dashboard:  http://localhost:8051"
echo "📊 Training Log:    tail -f $PROJECT_ROOT/training.log"
echo "📈 Dashboard Log:   tail -f $PROJECT_ROOT/dashboard.log"
echo "📝 Metrics File:    $PROJECT_ROOT/metrics.jsonl"
echo ""
echo "Process IDs:"
echo "  Dashboard: $DASHBOARD_PID"
echo "  Training:  $TRAINING_PID"
echo ""
echo "To stop the experiment:"
echo "  ./stop.sh"
echo ""
echo "To monitor training progress:"
echo "  tail -f $PROJECT_ROOT/training.log"
echo ""
echo "================================================================================"

# Show initial training output
echo ""
echo "Initial training output:"
sleep 2
tail -30 "$PROJECT_ROOT/training.log"

echo ""
echo "🔄 Experiment running in background. Open http://localhost:8051 to monitor."
echo ""
