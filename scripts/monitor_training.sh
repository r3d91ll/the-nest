#!/bin/bash
# Monitor BDH training progress

echo "=== BDH Training Monitor ==="
echo "Checking every 30 seconds..."
echo ""

while true; do
    clear
    echo "=== BDH Training Monitor ==="
    echo "Time: $(date)"
    echo ""

    # Check if process is running
    if ps aux | grep "python train_instrumented.py" | grep -v grep > /dev/null; then
        echo "✓ Training process is RUNNING"
        ps aux | grep "python train_instrumented.py" | grep -v grep | awk '{printf "  CPU: %s%%  MEM: %s%%\n", $3, $4}'
    else
        echo "✗ Training process has FINISHED or stopped"
    fi

    echo ""
    echo "=== GPU Usage ==="
    nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits | \
        awk -F', ' '{printf "  GPU %s (%s): %s%% | %s/%s MB\n", $1, $2, $3, $4, $5}'

    echo ""
    echo "=== Results Files ==="
    if [ -d "results" ]; then
        ls -lh results/ | tail -n +2 | awk '{printf "  %s  %s\n", $5, $9}'

        # Count checkpoints
        checkpoint_count=$(ls -d results/checkpoint_* 2>/dev/null | wc -l)
        echo ""
        echo "  Checkpoints: $checkpoint_count/4 (expecting at steps 200, 400, 600, 800)"
    else
        echo "  No results directory yet"
    fi

    echo ""
    echo "Press Ctrl+C to stop monitoring"
    echo "Refresh in 30 seconds..."

    sleep 30
done
