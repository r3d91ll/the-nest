#!/usr/bin/env python3
"""Test dashboard chart creation"""

import sys
from pathlib import Path
import json

sys.path.insert(0, str(Path(__file__).parent))

# Simulate dashboard loading
BDH_ROOT = Path("/home/todd/olympus/models/BDH")
EXPERIMENTS_DIR = BDH_ROOT / "experiments"

experiment_name = "hierarchical_spiral"
experiment_path = EXPERIMENTS_DIR / experiment_name

# Get latest run
runs_dir = experiment_path / "runs"
runs = sorted([d for d in runs_dir.iterdir() if d.is_dir()], reverse=True)
latest_run = runs[0] if runs else None

print(f"Testing dashboard chart creation...")
print(f"Experiment: {experiment_name}")
print(f"Latest run: {latest_run.name if latest_run else None}")
print()

if latest_run:
    metrics_file = latest_run / "metrics.jsonl"

    # Load metrics
    metrics_data = []
    with open(metrics_file, 'r') as f:
        for line in f:
            try:
                metrics_data.append(json.loads(line.strip()))
            except json.JSONDecodeError:
                continue

    print(f"✓ Loaded {len(metrics_data)} metrics entries")

    if not metrics_data:
        print("✗ NO METRICS DATA!")
        sys.exit(1)

    # Extract data
    iterations = [m['iteration'] for m in metrics_data if 'iteration' in m]
    losses = [m['loss'] for m in metrics_data if 'loss' in m]
    lrs = [m['lr'] for m in metrics_data if 'lr' in m]

    print(f"✓ Extracted {len(iterations)} iterations")
    print(f"✓ Extracted {len(losses)} losses")
    print(f"✓ Extracted {len(lrs)} learning rates")
    print()

    # Check for convergence data
    convergence_pcts = [m.get('convergence_pct', 0) for m in metrics_data]
    print(f"✓ Convergence data: {len([c for c in convergence_pcts if c > 0])} non-zero entries")
    print(f"  Latest convergence: {convergence_pcts[-1]:.2f}%")
    print()

    # Try creating charts
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots

        # Loss chart
        loss_fig = go.Figure()
        loss_fig.add_trace(go.Scatter(
            x=iterations[:len(losses)],
            y=losses,
            mode='lines',
            name='Training Loss',
            line=dict(color='#3498db', width=2)
        ))

        print(f"✓ Loss chart created: {len(loss_fig.data[0].x)} data points")

        # Convergence chart
        conv_fig = go.Figure()
        conv_fig.add_trace(go.Scatter(
            x=iterations[:len(convergence_pcts)],
            y=convergence_pcts,
            mode='lines',
            name='Convergence %',
            line=dict(color='#2ecc71', width=2)
        ))

        print(f"✓ Convergence chart created: {len(conv_fig.data[0].x)} data points")

        # GPU data
        gpu_utils = [m.get('gpu_util', 0) for m in metrics_data]
        gpu_mems = [m.get('gpu_mem_used', 0) for m in metrics_data]

        print(f"✓ GPU data: {len([g for g in gpu_utils if g > 0])} util entries, {len([g for g in gpu_mems if g > 0])} mem entries")

        print()
        print("=" * 60)
        print("✓ ALL CHARTS CREATED SUCCESSFULLY")
        print("=" * 60)
        print()
        print("If you're not seeing charts in the dashboard, the issue is:")
        print("1. JavaScript not loading the Plotly figures")
        print("2. Browser console errors")
        print("3. Dash callbacks not firing")
        print()
        print("Try:")
        print("- Check browser console (F12) for errors")
        print("- Hard refresh: Ctrl+Shift+R (or Cmd+Shift+R on Mac)")
        print("- Navigate directly to: http://localhost:8080/experiment/hierarchical_spiral")

    except Exception as e:
        print(f"✗ Chart creation FAILED: {e}")
        import traceback
        traceback.print_exc()
