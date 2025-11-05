#!/usr/bin/env python3
"""
Test chart axes to diagnose the infinite growth issue.
"""

import json
import sys
sys.path.insert(0, '/home/todd/olympus/models/BDH')

from src.utils.dashboard.components.live_metrics import create_loss_curve, create_convergence_chart

# Load actual metrics
metrics_file = "experiments/pedagogical_curriculum_control/runs/run_20251105_141851/metrics.jsonl"

with open(metrics_file, 'r') as f:
    metrics_data = [json.loads(line.strip()) for line in f]

print(f"Loaded {len(metrics_data)} metrics")

# Create loss curve
loss_fig = create_loss_curve(metrics_data)

print("\n=== LOSS CURVE ===")
if loss_fig.data:
    for i, trace in enumerate(loss_fig.data):
        print(f"\nTrace {i}: {trace.name}")
        print(f"  x (first 5): {list(trace.x[:5])}")
        print(f"  y (first 5): {list(trace.y[:5])}")
        print(f"  x length: {len(trace.x)}")
        print(f"  y length: {len(trace.y)}")
        print(f"  x range: {min(trace.x)} to {max(trace.x)}")
        print(f"  y range: {min(trace.y)} to {max(trace.y)}")

print(f"\nLayout:")
print(f"  xaxis_title: {loss_fig.layout.xaxis.title.text}")
print(f"  yaxis_title: {loss_fig.layout.yaxis.title.text}")

# Create convergence chart
conv_fig = create_convergence_chart(metrics_data)

print("\n=== CONVERGENCE CHART ===")
if conv_fig.data:
    for i, trace in enumerate(conv_fig.data):
        print(f"\nTrace {i}: {trace.name}")
        print(f"  x (first 5): {list(trace.x[:5])}")
        print(f"  y (first 5): {list(trace.y[:5])}")
        print(f"  x length: {len(trace.x)}")
        print(f"  y length: {len(trace.y)}")
        if len(trace.x) > 0:
            print(f"  x range: {min(trace.x)} to {max(trace.x)}")
            print(f"  y range: {min(trace.y)} to {max(trace.y)}")
else:
    print("No data in convergence chart")

print(f"\nLayout:")
print(f"  xaxis_title: {conv_fig.layout.xaxis.title.text}")
print(f"  yaxis_title: {conv_fig.layout.yaxis.title.text}")
