"""
Live Metrics Monitor Component

Reusable component for real-time training metrics monitoring.
"""

import json
import time
import subprocess
from pathlib import Path
from collections import deque
from typing import Dict, List, Optional

import psutil
import plotly.graph_objects as go


class LiveMetricsMonitor:
    """
    Monitor that loads and displays live training metrics from JSONL files.

    Usage:
        monitor = LiveMetricsMonitor(metrics_file)
        all_metrics, latest = monitor.get_latest_metrics()
    """

    def __init__(self, metrics_file: Path, max_cache: int = 10000):
        """
        Initialize the metrics monitor.

        Args:
            metrics_file: Path to metrics.jsonl file
            max_cache: Maximum number of metrics to cache in memory
        """
        self.metrics_file = metrics_file
        self.metrics_cache = deque(maxlen=max_cache)
        self.last_read_line = 0

    def load_metrics(self) -> List[Dict]:
        """Load new metrics from JSONL file."""
        if not self.metrics_file.exists():
            return []

        new_metrics = []
        with open(self.metrics_file, 'r') as f:
            for i, line in enumerate(f):
                if i < self.last_read_line:
                    continue
                try:
                    metric = json.loads(line.strip())
                    new_metrics.append(metric)
                    self.metrics_cache.append(metric)
                    self.last_read_line = i + 1
                except json.JSONDecodeError:
                    continue

        return new_metrics

    def get_latest_metrics(self) -> tuple[List[Dict], Dict]:
        """
        Get all metrics and latest values.

        Returns:
            Tuple of (all_metrics, latest_metric)
        """
        self.load_metrics()

        all_metrics = list(self.metrics_cache)

        if all_metrics:
            latest = all_metrics[-1]
        else:
            latest = {
                'iteration': 0,
                'loss': 0.0,
                'current_level': 0,
                'gpu_util': 0,
                'gpu_mem_used': 0
            }

        return all_metrics, latest


def get_gpu_metrics() -> Dict[str, float]:
    """Get GPU utilization and memory."""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=2
        )
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            gpu0 = lines[0].split(',')
            return {
                'gpu_util': float(gpu0[0]),
                'gpu_mem_used': float(gpu0[1]),
                'gpu_mem_total': float(gpu0[2])
            }
    except Exception:
        pass
    return {'gpu_util': 0, 'gpu_mem_used': 0, 'gpu_mem_total': 1}


def get_system_metrics() -> Dict[str, float]:
    """Get CPU and RAM metrics."""
    return {
        'cpu_percent': psutil.cpu_percent(interval=None),
        'ram_percent': psutil.virtual_memory().percent,
        'ram_used_gb': psutil.virtual_memory().used / (1024**3),
        'ram_total_gb': psutil.virtual_memory().total / (1024**3)
    }


def create_loss_curve(all_metrics: List[Dict]) -> go.Figure:
    """Create loss curve chart."""
    if not all_metrics:
        return go.Figure().add_annotation(
            text="Waiting for data...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20)
        )

    iterations = [m['iteration'] for m in all_metrics if 'loss' in m]
    losses = [m['loss'] for m in all_metrics if 'loss' in m]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=iterations, y=losses,
        mode='lines',
        name='Loss',
        line=dict(color='#e74c3c', width=2)
    ))

    fig.update_layout(
        title='Training Loss',
        xaxis_title='Iteration',
        yaxis_title='Loss',
        hovermode='x unified',
        template='plotly_white'
    )

    return fig


def create_gpu_memory_chart(all_metrics: List[Dict]) -> go.Figure:
    """Create GPU memory usage chart."""
    if not all_metrics:
        return go.Figure().add_annotation(
            text="Waiting for data...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20)
        )

    iterations = [m['iteration'] for m in all_metrics if 'gpu_mem_used' in m]
    mem_used = [m['gpu_mem_used'] / 1024 for m in all_metrics if 'gpu_mem_used' in m]  # Convert to GB
    mem_total = [m.get('gpu_mem_total', 48000) / 1024 for m in all_metrics if 'gpu_mem_used' in m]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=iterations, y=mem_used,
        mode='lines',
        name='Used',
        line=dict(color='#9b59b6', width=2),
        fill='tozeroy'
    ))

    if mem_total:
        fig.add_hline(
            y=mem_total[0],
            line_dash="dash",
            line_color="#7f8c8d",
            annotation_text=f"Total: {mem_total[0]:.1f} GB"
        )

    fig.update_layout(
        title='GPU Memory Usage',
        xaxis_title='Iteration',
        yaxis_title='Memory (GB)',
        hovermode='x unified',
        template='plotly_white'
    )

    return fig


def create_system_resources_chart(all_metrics: List[Dict]) -> go.Figure:
    """Create CPU and RAM usage chart."""
    if not all_metrics:
        return go.Figure().add_annotation(
            text="Waiting for data...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20)
        )

    iterations = [m['iteration'] for m in all_metrics if 'cpu_percent' in m]
    cpu = [m['cpu_percent'] for m in all_metrics if 'cpu_percent' in m]
    ram = [m['ram_percent'] for m in all_metrics if 'ram_percent' in m]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=iterations, y=cpu,
        mode='lines',
        name='CPU %',
        line=dict(color='#3498db', width=2)
    ))
    fig.add_trace(go.Scatter(
        x=iterations, y=ram,
        mode='lines',
        name='RAM %',
        line=dict(color='#2ecc71', width=2)
    ))

    fig.update_layout(
        title='System Resources',
        xaxis_title='Iteration',
        yaxis_title='Utilization (%)',
        hovermode='x unified',
        template='plotly_white',
        yaxis=dict(range=[0, 100])
    )

    return fig


def create_cross_modal_alignment_chart(all_metrics: List[Dict]) -> go.Figure:
    """Create cross-modal alignment metrics chart."""
    if not all_metrics:
        return go.Figure().add_annotation(
            text="Waiting for convergence data...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20)
        )

    # Extract alignment metrics
    alignment_data = {}
    for metric_name in ['image_audio_L2', 'image_audio_L3', 'text_image_L2', 'text_audio_L2', 'all_three_L3']:
        values = [m.get(metric_name) for m in all_metrics if metric_name in m]
        iterations = [m['iteration'] for m in all_metrics if metric_name in m]
        if values:
            alignment_data[metric_name] = (iterations, values)

    if not alignment_data:
        return go.Figure().add_annotation(
            text="No alignment data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color='gray')
        )

    fig = go.Figure()

    colors = {
        'image_audio_L2': '#3498db',
        'image_audio_L3': '#2980b9',
        'text_image_L2': '#2ecc71',
        'text_audio_L2': '#27ae60',
        'all_three_L3': '#e74c3c'
    }

    for name, (iters, vals) in alignment_data.items():
        fig.add_trace(go.Scatter(
            x=iters, y=vals,
            mode='lines',
            name=name,
            line=dict(color=colors.get(name, '#95a5a6'), width=2)
        ))

    fig.update_layout(
        title='Cross-Modal Alignment by Layer',
        xaxis_title='Iteration',
        yaxis_title='Alignment Score',
        hovermode='x unified',
        template='plotly_white',
        legend=dict(x=1.05, y=1)
    )

    return fig


def create_level_progression_chart(all_metrics: List[Dict], level_names: Optional[Dict[int, str]] = None) -> go.Figure:
    """Create curriculum level progression chart."""
    if not all_metrics:
        return go.Figure().add_annotation(
            text="Waiting for level data...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20)
        )

    iterations = [m['iteration'] for m in all_metrics if 'current_level' in m]
    levels = [m['current_level'] for m in all_metrics if 'current_level' in m]

    if not levels:
        return go.Figure().add_annotation(
            text="No level data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color='gray')
        )

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=iterations, y=levels,
        mode='lines+markers',
        name='Level',
        line=dict(color='#e67e22', width=3),
        marker=dict(size=8)
    ))

    # Add level grid lines
    max_level = max(levels) if levels else 5
    for level in range(max_level + 1):
        fig.add_hline(y=level, line_dash="dot", line_color="#bdc3c7", opacity=0.5)

    fig.update_layout(
        title='Curriculum Level Progression',
        xaxis_title='Iteration',
        yaxis_title='Level',
        yaxis=dict(tickmode='linear', tick0=0, dtick=1, range=[-0.5, max_level + 0.5]),
        hovermode='x unified',
        template='plotly_white'
    )

    return fig
