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
    """Create loss curve chart (supports both old and new formats)."""
    if not all_metrics:
        return go.Figure().add_annotation(
            text="Waiting for data...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20)
        )

    # Limit to last 10,000 points to prevent infinite growth
    max_points = 10000
    if len(all_metrics) > max_points:
        all_metrics = all_metrics[-max_points:]

    fig = go.Figure()

    # Check if new format (train_loss/val_loss) or old format (loss)
    has_new_format = any('train_loss' in m for m in all_metrics)

    if has_new_format:
        # New format: separate train and val loss
        train_iterations = [m['iteration'] for m in all_metrics if 'train_loss' in m]
        train_losses = [m['train_loss'] for m in all_metrics if 'train_loss' in m]

        val_iterations = [m['iteration'] for m in all_metrics if 'val_loss' in m]
        val_losses = [m['val_loss'] for m in all_metrics if 'val_loss' in m]

        if train_losses:
            fig.add_trace(go.Scatter(
                x=train_iterations, y=train_losses,  # CORRECT: x=iterations (horizontal), y=losses (vertical)
                mode='lines',
                name='Train Loss',
                line=dict(color='#e74c3c', width=2)
            ))

        if val_losses:
            fig.add_trace(go.Scatter(
                x=val_iterations, y=val_losses,  # CORRECT: x=iterations (horizontal), y=losses (vertical)
                mode='lines',
                name='Val Loss',
                line=dict(color='#3498db', width=2, dash='dash')
            ))
    else:
        # Old format: single 'loss' field
        iterations = [m['iteration'] for m in all_metrics if 'loss' in m]
        losses = [m['loss'] for m in all_metrics if 'loss' in m]

        # DEBUG: Print what we're actually plotting
        if losses:
            print(f"[DEBUG] Loss curve: {len(iterations)} points")
            print(f"[DEBUG] iterations (x): first={iterations[:3]}, last={iterations[-3:]}")
            print(f"[DEBUG] losses (y): first={losses[:3]}, last={losses[-3:]}")
            print(f"[DEBUG] x range: {min(iterations)} to {max(iterations)}")
            print(f"[DEBUG] y range: {min(losses)} to {max(losses)}")
            print(f"[DEBUG] x type: {type(iterations[0])}, y type: {type(losses[0])}")
            print(f"[DEBUG] x is list: {type(iterations)}, y is list: {type(losses)}")

            fig.add_trace(go.Scatter(
                x=iterations, y=losses,  # CORRECT: x=iterations (horizontal), y=losses (vertical)
                mode='lines',
                name='Loss',
                line=dict(color='#e74c3c', width=2)
            ))

            # DEBUG: Check what Plotly actually received
            print(f"[DEBUG] After add_trace:")
            print(f"[DEBUG]   fig.data[0].x type: {type(fig.data[0].x)}")
            print(f"[DEBUG]   fig.data[0].y type: {type(fig.data[0].y)}")
            print(f"[DEBUG]   fig.data[0].x[:3]: {fig.data[0].x[:3]}")
            print(f"[DEBUG]   fig.data[0].y[:3]: {fig.data[0].y[:3]}")

    fig.update_layout(
        title='Training Loss',
        xaxis_title='Iteration',
        yaxis_title='Loss',
        hovermode='x unified',
        template='plotly_white',
        height=400,
        autosize=True,  # Allow horizontal sizing to container
        xaxis=dict(type='linear', fixedrange=True),
        yaxis=dict(type='linear', fixedrange=True),
        uirevision=False
    )

    return fig


def create_gpu_memory_chart(all_metrics: List[Dict]) -> go.Figure:
    """Create GPU memory usage chart (supports both old and new formats)."""
    if not all_metrics:
        return go.Figure().add_annotation(
            text="Waiting for data...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20)
        )

    # Support both 'gpu_mem_used' (old) and 'gpu_memory_used' (new)
    iterations = []
    mem_used = []
    mem_total = []

    for m in all_metrics:
        # Check for either old or new field names
        gpu_mem = m.get('gpu_memory_used', m.get('gpu_mem_used'))

        if gpu_mem is not None:
            iterations.append(m['iteration'])
            mem_used.append(gpu_mem / 1024)  # Convert MB to GB
            mem_total.append(m.get('gpu_mem_total', 48000) / 1024)

    if not mem_used:
        return go.Figure().add_annotation(
            text="No GPU memory data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color='gray')
        )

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
        template='plotly_white',
        uirevision=False  # Prevent infinite axis growth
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

    # Limit to last 10,000 points to prevent infinite growth
    max_points = 10000
    if len(all_metrics) > max_points:
        all_metrics = all_metrics[-max_points:]

    # Build x and y together with same filter to ensure alignment
    cpu_iterations = [m['iteration'] for m in all_metrics if 'cpu_percent' in m]
    cpu = [m['cpu_percent'] for m in all_metrics if 'cpu_percent' in m]

    ram_iterations = [m['iteration'] for m in all_metrics if 'ram_percent' in m]
    ram = [m['ram_percent'] for m in all_metrics if 'ram_percent' in m]

    fig = go.Figure()

    # DEBUG: Print what we're actually plotting
    if cpu:
        print(f"[DEBUG] System Resources - CPU: {len(cpu_iterations)} points")
        print(f"[DEBUG] CPU iterations (x): first={cpu_iterations[:3]}, last={cpu_iterations[-3:]}")
        print(f"[DEBUG] CPU values (y): first={cpu[:3]}, last={cpu[-3:]}")
        print(f"[DEBUG] CPU x range: {min(cpu_iterations)} to {max(cpu_iterations)}")
        print(f"[DEBUG] CPU y range: {min(cpu)} to {max(cpu)}")
        print(f"[DEBUG] CPU x type: {type(cpu_iterations[0])}, y type: {type(cpu[0])}")

        fig.add_trace(go.Scatter(
            x=cpu_iterations, y=cpu,
            mode='lines',
            name='CPU %',
            line=dict(color='#3498db', width=2)
        ))

        # DEBUG: Check what Plotly received
        print(f"[DEBUG] After CPU add_trace:")
        print(f"[DEBUG]   fig.data[0].x type: {type(fig.data[0].x)}")
        print(f"[DEBUG]   fig.data[0].y type: {type(fig.data[0].y)}")
        print(f"[DEBUG]   fig.data[0].x[:3]: {list(fig.data[0].x[:3])}")
        print(f"[DEBUG]   fig.data[0].y[:3]: {list(fig.data[0].y[:3])}")

    if ram:
        print(f"[DEBUG] System Resources - RAM: {len(ram_iterations)} points")
        print(f"[DEBUG] RAM iterations (x): first={ram_iterations[:3]}, last={ram_iterations[-3:]}")
        print(f"[DEBUG] RAM values (y): first={ram[:3]}, last={ram[-3:]}")

        fig.add_trace(go.Scatter(
            x=ram_iterations, y=ram,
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
        height=400,
        autosize=True,  # Allow horizontal sizing to container
        xaxis=dict(type='linear', fixedrange=True),
        yaxis=dict(type='linear', fixedrange=True),
        uirevision=False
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
        legend=dict(x=1.05, y=1),
        uirevision=False
    )

    return fig


def create_gradient_norm_chart(all_metrics: List[Dict]) -> go.Figure:
    """Create gradient norm chart."""
    if not all_metrics:
        return go.Figure().add_annotation(
            text="Waiting for data...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20)
        )

    # Support both 'gradient_norm' and 'grad_norm' field names
    iterations = [m['iteration'] for m in all_metrics if ('gradient_norm' in m or 'grad_norm' in m)]
    grad_norms = [m.get('gradient_norm', m.get('grad_norm', 0)) for m in all_metrics if ('gradient_norm' in m or 'grad_norm' in m)]

    if not grad_norms:
        return go.Figure().add_annotation(
            text="No gradient norm data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color='gray')
        )

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=iterations, y=grad_norms,
        mode='lines',
        name='Gradient Norm',
        line=dict(color='#e74c3c', width=2)
    ))

    fig.update_layout(
        title='Gradient Norm (L2)',
        xaxis_title='Iteration',
        yaxis_title='Gradient Norm',
        hovermode='x unified',
        template='plotly_white',
        uirevision=False  # Prevent infinite axis growth
    )

    return fig


def create_gpu_temperature_chart(all_metrics: List[Dict]) -> go.Figure:
    """Create GPU temperature chart."""
    if not all_metrics:
        return go.Figure().add_annotation(
            text="Waiting for data...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20)
        )

    # Limit to last 10,000 points to prevent infinite growth
    max_points = 10000
    if len(all_metrics) > max_points:
        all_metrics = all_metrics[-max_points:]

    iterations = [m['iteration'] for m in all_metrics if 'gpu_temp' in m]
    temps = [m['gpu_temp'] for m in all_metrics if 'gpu_temp' in m]

    if not temps:
        return go.Figure().add_annotation(
            text="No GPU temperature data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color='gray')
        )

    # DEBUG: Print what we're actually plotting
    print(f"[DEBUG] GPU Temperature: {len(iterations)} points")
    print(f"[DEBUG] GPU temp iterations (x): first={iterations[:3]}, last={iterations[-3:]}")
    print(f"[DEBUG] GPU temps (y): first={temps[:3]}, last={temps[-3:]}")
    print(f"[DEBUG] GPU temp x range: {min(iterations)} to {max(iterations)}")
    print(f"[DEBUG] GPU temp y range: {min(temps)} to {max(temps)}")
    print(f"[DEBUG] GPU temp x type: {type(iterations[0])}, y type: {type(temps[0])}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=iterations, y=temps,
        mode='lines',
        name='GPU Temperature',
        line=dict(color='#e67e22', width=2),
        fill='tozeroy'
    ))

    # DEBUG: Check what Plotly received
    print(f"[DEBUG] After GPU temp add_trace:")
    print(f"[DEBUG]   fig.data[0].x type: {type(fig.data[0].x)}")
    print(f"[DEBUG]   fig.data[0].y type: {type(fig.data[0].y)}")
    print(f"[DEBUG]   fig.data[0].x[:3]: {list(fig.data[0].x[:3])}")
    print(f"[DEBUG]   fig.data[0].y[:3]: {list(fig.data[0].y[:3])}")

    # Add warning zone (80°C+)
    if max(temps) > 80:
        fig.add_hrect(
            y0=80, y1=100,
            fillcolor='#e74c3c', opacity=0.1,
            line_width=0,
            annotation_text="Warning Zone"
        )

    fig.update_layout(
        title='GPU Temperature',
        xaxis_title='Iteration',
        yaxis_title='Temperature (°C)',
        hovermode='x unified',
        template='plotly_white',
        height=400,
        autosize=True,  # Allow horizontal sizing to container
        xaxis=dict(type='linear', fixedrange=True),
        yaxis=dict(type='linear', fixedrange=True),
        uirevision=False
    )

    return fig


def create_gpu_power_chart(all_metrics: List[Dict]) -> go.Figure:
    """Create GPU power consumption chart."""
    if not all_metrics:
        return go.Figure().add_annotation(
            text="Waiting for data...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20)
        )

    iterations = [m['iteration'] for m in all_metrics if 'gpu_power' in m]
    power = [m['gpu_power'] for m in all_metrics if 'gpu_power' in m]

    if not power:
        return go.Figure().add_annotation(
            text="No GPU power data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color='gray')
        )

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=iterations, y=power,
        mode='lines',
        name='GPU Power',
        line=dict(color='#16a085', width=2),
        fill='tozeroy'
    ))

    fig.update_layout(
        title='GPU Power Consumption',
        xaxis_title='Iteration',
        yaxis_title='Power (W)',
        hovermode='x unified',
        template='plotly_white',
        uirevision=False  # Prevent infinite axis growth
    )

    return fig


def create_gpu_utilization_chart(all_metrics: List[Dict]) -> go.Figure:
    """Create GPU utilization chart."""
    if not all_metrics:
        return go.Figure().add_annotation(
            text="Waiting for data...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20)
        )

    # Limit to last 10,000 points to prevent infinite growth
    max_points = 10000
    if len(all_metrics) > max_points:
        all_metrics = all_metrics[-max_points:]

    iterations = [m['iteration'] for m in all_metrics if 'gpu_util' in m]
    gpu_util = [m['gpu_util'] for m in all_metrics if 'gpu_util' in m]

    if not gpu_util:
        return go.Figure().add_annotation(
            text="No GPU utilization data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color='gray')
        )

    # DEBUG: Print what we're actually plotting
    print(f"[DEBUG] GPU Utilization: {len(iterations)} points")
    print(f"[DEBUG] GPU util iterations (x): first={iterations[:3]}, last={iterations[-3:]}")
    print(f"[DEBUG] GPU utils (y): first={gpu_util[:3]}, last={gpu_util[-3:]}")
    print(f"[DEBUG] GPU util x range: {min(iterations)} to {max(iterations)}")
    print(f"[DEBUG] GPU util y range: {min(gpu_util)} to {max(gpu_util)}")
    print(f"[DEBUG] GPU util x type: {type(iterations[0])}, y type: {type(gpu_util[0])}")

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=iterations, y=gpu_util,
        mode='lines',
        name='GPU Utilization',
        line=dict(color='#9b59b6', width=2),
        fill='tozeroy'
    ))

    # DEBUG: Check what Plotly received
    print(f"[DEBUG] After GPU util add_trace:")
    print(f"[DEBUG]   fig.data[0].x type: {type(fig.data[0].x)}")
    print(f"[DEBUG]   fig.data[0].y type: {type(fig.data[0].y)}")
    print(f"[DEBUG]   fig.data[0].x[:3]: {list(fig.data[0].x[:3])}")
    print(f"[DEBUG]   fig.data[0].y[:3]: {list(fig.data[0].y[:3])}")

    fig.update_layout(
        title='GPU Utilization',
        xaxis_title='Iteration',
        yaxis_title='Utilization (%)',
        hovermode='x unified',
        template='plotly_white',
        height=400,
        autosize=True,  # Allow horizontal sizing to container
        xaxis=dict(type='linear', fixedrange=True),
        yaxis=dict(type='linear', fixedrange=True),
        uirevision=False
    )

    return fig


def create_learning_rate_chart(all_metrics: List[Dict]) -> go.Figure:
    """Create learning rate chart."""
    if not all_metrics:
        return go.Figure().add_annotation(
            text="Waiting for data...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20)
        )

    # Support both 'learning_rate' and 'lr' field names
    iterations = [m['iteration'] for m in all_metrics if ('learning_rate' in m or 'lr' in m)]
    lrs = [m.get('learning_rate', m.get('lr', 0)) for m in all_metrics if ('learning_rate' in m or 'lr' in m)]

    if not lrs:
        return go.Figure().add_annotation(
            text="No learning rate data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color='gray')
        )

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=iterations, y=lrs,
        mode='lines',
        name='Learning Rate',
        line=dict(color='#f39c12', width=2)
    ))

    fig.update_layout(
        title='Learning Rate',
        xaxis_title='Iteration',
        yaxis_title='Learning Rate',
        hovermode='x unified',
        template='plotly_white',
        yaxis_type='log',  # Log scale for learning rate
        uirevision=False
    )

    return fig


def create_convergence_chart(all_metrics: List[Dict]) -> go.Figure:
    """Create convergence and stability chart (calculates from loss if not logged)."""
    if not all_metrics:
        return go.Figure().add_annotation(
            text="Waiting for data...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20)
        )

    # Check if convergence_pct is already logged
    has_convergence_data = any('convergence_pct' in m for m in all_metrics)

    if has_convergence_data:
        # Use pre-calculated convergence data
        iterations = [m['iteration'] for m in all_metrics if 'convergence_pct' in m]
        convergence = [m['convergence_pct'] for m in all_metrics if 'convergence_pct' in m]
        stability = [m.get('stability_pct', 0) for m in all_metrics if 'convergence_pct' in m]
    else:
        # Calculate convergence from loss history
        import numpy as np

        # Support both 'loss' and 'train_loss' field names
        losses = [m.get('loss', m.get('train_loss')) for m in all_metrics if ('loss' in m or 'train_loss' in m)]
        iters = [m['iteration'] for m in all_metrics if ('loss' in m or 'train_loss' in m)]

        if len(losses) < 1000:  # Need at least 1000 points for meaningful convergence
            return go.Figure().add_annotation(
                text=f"Accumulating data... ({len(losses)}/1000 iterations needed)",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False,
                font=dict(size=16, color='gray')
            )

        # Calculate rolling convergence
        window = 500
        convergence_threshold = 0.05  # 5%
        stability_threshold = 0.02    # 2%

        iterations = []
        convergence = []
        stability = []

        for i in range(1000, len(losses)):
            recent_losses = losses[i-window:i]
            older_losses = losses[i-2*window:i-window]

            recent_loss = np.mean(recent_losses)
            older_loss = np.mean(older_losses)

            if older_loss > 0:
                loss_change = abs(recent_loss - older_loss) / older_loss
                conv_pct = max(0, min(100, (1 - loss_change / convergence_threshold) * 100))

                recent_std = np.std(recent_losses)
                recent_cv = recent_std / recent_loss if recent_loss > 0 else float('inf')
                stab_pct = max(0, min(100, (1 - recent_cv / stability_threshold) * 100))

                iterations.append(iters[i])
                convergence.append(conv_pct)
                stability.append(stab_pct)

    if not convergence:
        return go.Figure().add_annotation(
            text="Calculating convergence...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color='gray')
        )

    fig = go.Figure()

    # DEBUG
    print(f"[DEBUG] Convergence chart: {len(iterations)} points")
    print(f"[DEBUG] iterations (x): first={iterations[:3]}, last={iterations[-3:]}")
    print(f"[DEBUG] convergence (y): first={convergence[:3]}, last={convergence[-3:]}")
    print(f"[DEBUG] x range: {min(iterations)} to {max(iterations)}")
    print(f"[DEBUG] y range: {min(convergence)} to {max(convergence)}")

    # Convergence percentage
    fig.add_trace(go.Scatter(
        x=iterations, y=convergence,  # CORRECT: x=iterations (horizontal), y=convergence (vertical)
        mode='lines',
        name='Convergence %',
        line=dict(color='#2ecc71', width=2)
        # Removed fill='tozeroy' - might be causing issues
    ))

    # Stability percentage
    if any(s > 0 for s in stability):
        fig.add_trace(go.Scatter(
            x=iterations, y=stability,  # CORRECT: x=iterations (horizontal), y=stability (vertical)
            mode='lines',
            name='Stability %',
            line=dict(color='#3498db', width=2, dash='dash')
        ))

    # Add target line at 95%
    fig.add_hline(
        y=95,
        line_dash="dot",
        line_color="#e74c3c",
        annotation_text="95% Target",
        annotation_position="right"
    )

    fig.update_layout(
        title='Convergence & Stability Progress',
        xaxis_title='Iteration',
        yaxis_title='Percentage (%)',
        hovermode='x unified',
        template='plotly_white',
        height=400,
        autosize=True,  # Allow horizontal sizing to container
        xaxis=dict(type='linear', fixedrange=True),
        yaxis=dict(type='linear', range=[0, 100], fixedrange=True),
        uirevision=False
    )

    return fig


def create_bdh_metrics_chart(all_metrics: List[Dict]) -> go.Figure:
    """Create BDH-specific metrics chart (Hebbian sparsity, D_eff, beta)."""
    if not all_metrics:
        return go.Figure().add_annotation(
            text="Waiting for BDH metrics...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20)
        )

    # Extract BDH metrics
    hebbian_iters = [m['iteration'] for m in all_metrics if 'hebbian_sparsity_pct' in m]
    hebbian_sparsity = [m['hebbian_sparsity_pct'] for m in all_metrics if 'hebbian_sparsity_pct' in m]

    deff_iters = [m['iteration'] for m in all_metrics if 'D_eff_ratio' in m]
    deff_ratio = [m['D_eff_ratio'] * 100 for m in all_metrics if 'D_eff_ratio' in m]  # Convert to percentage

    beta_iters = [m['iteration'] for m in all_metrics if 'beta_collapse' in m]
    beta_collapse = [m['beta_collapse'] for m in all_metrics if 'beta_collapse' in m]

    if not (hebbian_sparsity or deff_ratio or beta_collapse):
        return go.Figure().add_annotation(
            text="No BDH metrics available yet",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color='gray')
        )

    # Create subplots (3 rows)
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=('Hebbian Sparsity (Target: 4-5%)', 'D_eff Ratio (Target: >8%, ideal >30%)', 'Beta Collapse (Target: <2.0)'),
        vertical_spacing=0.1,
        specs=[[{"secondary_y": False}], [{"secondary_y": False}], [{"secondary_y": False}]]
    )

    # Hebbian Sparsity (sparse data - only every 100 iterations)
    if hebbian_sparsity:
        fig.add_trace(
            go.Scatter(x=hebbian_iters, y=hebbian_sparsity,
                      mode='lines+markers',  # Show markers for sparse data
                      name='Hebbian Sparsity %',
                      line=dict(color='#3498db', width=2),
                      marker=dict(size=4, color='#3498db'),
                      connectgaps=True),  # Explicitly connect sparse points
            row=1, col=1
        )
        # Target range
        fig.add_hrect(y0=4, y1=5, line_width=0, fillcolor='#2ecc71', opacity=0.1, row=1, col=1)

    # D_eff Ratio (sparse data - only every 100 iterations)
    if deff_ratio:
        fig.add_trace(
            go.Scatter(x=deff_iters, y=deff_ratio,
                      mode='lines+markers',  # Show markers for sparse data
                      name='D_eff Ratio %',
                      line=dict(color='#2ecc71', width=2),
                      marker=dict(size=4, color='#2ecc71'),
                      connectgaps=True),  # Explicitly connect sparse points
            row=2, col=1
        )
        # Minimum target (8%)
        fig.add_hline(y=8, line_dash="dash", line_color="#e74c3c", annotation_text="Min (8%)", row=2, col=1)
        # Ideal target (30%)
        fig.add_hline(y=30, line_dash="dash", line_color="#2ecc71", annotation_text="Ideal (30%)", row=2, col=1)

    # Beta Collapse (sparse data - only every 100 iterations)
    if beta_collapse:
        fig.add_trace(
            go.Scatter(x=beta_iters, y=beta_collapse,
                      mode='lines+markers',  # Show markers for sparse data
                      name='Beta Collapse',
                      line=dict(color='#e74c3c', width=2),
                      marker=dict(size=4, color='#e74c3c'),
                      connectgaps=True),  # Explicitly connect sparse points
            row=3, col=1
        )
        # Warning threshold
        fig.add_hline(y=2.0, line_dash="dash", line_color="#e74c3c", annotation_text="Max (2.0)", row=3, col=1)
        # Ideal zone
        fig.add_hrect(y0=0, y1=2.0, line_width=0, fillcolor='#2ecc71', opacity=0.1, row=3, col=1)

    fig.update_xaxes(title_text="Iteration", row=3, col=1)
    fig.update_yaxes(title_text="%", row=1, col=1)
    fig.update_yaxes(title_text="%", row=2, col=1)
    fig.update_yaxes(title_text="β", row=3, col=1)

    fig.update_layout(
        title='BDH Metrics: Hebbian Sparsity, D_eff, Beta Collapse',
        height=800,
        showlegend=False,
        hovermode='x unified',
        template='plotly_white',
        uirevision=False
    )

    return fig


def create_layer_activations_chart(all_metrics: List[Dict], n_layers: int = 12) -> go.Figure:
    """Create layer-wise activation chart (adapts to model size)."""
    if not all_metrics:
        return go.Figure().add_annotation(
            text="Waiting for layer activation data...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20)
        )

    # Detect number of layers from metrics
    layer_keys = [f'layer_{i}_activation' for i in range(n_layers)]
    has_layer_data = any(any(key in m for key in layer_keys) for m in all_metrics)

    if not has_layer_data:
        return go.Figure().add_annotation(
            text="No layer activation data available yet",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color='gray')
        )

    fig = go.Figure()

    # Add trace for each layer
    colors = [
        '#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c',
        '#e67e22', '#34495e', '#16a085', '#c0392b', '#8e44ad', '#d35400'
    ]

    for layer_idx in range(n_layers):
        layer_key = f'layer_{layer_idx}_activation'
        iterations = [m['iteration'] for m in all_metrics if layer_key in m]
        activations = [m[layer_key] for m in all_metrics if layer_key in m]

        if activations:
            fig.add_trace(go.Scatter(
                x=iterations, y=activations,
                mode='lines',
                name=f'Layer {layer_idx}',
                line=dict(color=colors[layer_idx % len(colors)], width=2)
            ))

    fig.update_layout(
        title=f'Layer Activations ({n_layers} Layers)',
        xaxis_title='Iteration',
        yaxis_title='Mean Activation',
        hovermode='x unified',
        template='plotly_white',
        height=500,
        legend=dict(x=1.05, y=1),
        uirevision=False
    )

    return fig


def create_active_neurons_chart(all_metrics: List[Dict], n_layers: int = 12) -> go.Figure:
    """Create chart showing count of active neurons per layer (for 256 primitives hypothesis)."""
    if not all_metrics:
        return go.Figure().add_annotation(
            text="Waiting for active neuron data...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20)
        )

    # Detect number of layers from metrics
    layer_keys = [f'layer_{i}_active_neurons' for i in range(n_layers)]
    has_layer_data = any(any(key in m for key in layer_keys) for m in all_metrics)

    if not has_layer_data:
        return go.Figure().add_annotation(
            text="No active neuron data available yet",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color='gray')
        )

    fig = go.Figure()

    # Add trace for each layer
    colors = [
        '#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c',
        '#e67e22', '#34495e', '#16a085', '#c0392b', '#8e44ad', '#d35400'
    ]

    for layer_idx in range(n_layers):
        layer_key = f'layer_{layer_idx}_active_neurons'
        iterations = [m['iteration'] for m in all_metrics if layer_key in m]
        active_counts = [m[layer_key] for m in all_metrics if layer_key in m]

        if active_counts:
            fig.add_trace(go.Scatter(
                x=iterations, y=active_counts,
                mode='lines',
                name=f'Layer {layer_idx}',
                line=dict(color=colors[layer_idx % len(colors)], width=2)
            ))

    # Add horizontal line at 256 (hypothesis: 256 primitives on Layer 0)
    fig.add_hline(
        y=256,
        line_dash="dash",
        line_color="#2ecc71",
        annotation_text="Hypothesis: 256 primitives",
        annotation_position="right"
    )

    fig.update_layout(
        title=f'Active Neurons per Layer ({n_layers} Layers)',
        xaxis_title='Iteration',
        yaxis_title='Count of Active Neurons',
        hovermode='x unified',
        template='plotly_white',
        height=500,
        legend=dict(x=1.05, y=1),
        uirevision=False
    )

    return fig


def create_phase_progression_chart(all_metrics: List[Dict]) -> go.Figure:
    """Create phase progression chart (for multi-phase curricula)."""
    if not all_metrics:
        return go.Figure().add_annotation(
            text="Waiting for phase data...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20)
        )

    # Check if phase data exists
    has_phase_data = any('phase' in m for m in all_metrics)

    if not has_phase_data:
        return go.Figure().add_annotation(
            text="No phase progression data available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color='gray')
        )

    iterations = [m['iteration'] for m in all_metrics if 'phase' in m]
    phases = [m['phase'] for m in all_metrics if 'phase' in m]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=iterations, y=phases,
        mode='lines+markers',
        name='Curriculum Phase',
        line=dict(color='#e67e22', width=3),
        marker=dict(size=8)
    ))

    # Add phase grid lines
    max_phase = max(phases) if phases else 3
    for phase in range(1, max_phase + 1):
        fig.add_hline(y=phase, line_dash="dot", line_color="#bdc3c7", opacity=0.5)

    fig.update_layout(
        title='Curriculum Phase Progression',
        xaxis_title='Iteration',
        yaxis_title='Phase',
        yaxis=dict(tickmode='linear', tick0=1, dtick=1, range=[0.5, max_phase + 0.5]),
        hovermode='x unified',
        template='plotly_white',
        height=300,
        uirevision=False
    )

    return fig


def create_level_progression_chart(all_metrics: List[Dict], level_names: Optional[Dict[int, str]] = None) -> go.Figure:
    """Create curriculum level progression chart (supports both old and new formats)."""
    if not all_metrics:
        return go.Figure().add_annotation(
            text="Waiting for level data...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=20)
        )

    # Support both 'current_level' (old) and 'curriculum_level' (new)
    has_new_format = any('curriculum_level' in m for m in all_metrics)

    if has_new_format:
        # New format: curriculum_level, level_name, cycle_count
        iterations = [m['iteration'] for m in all_metrics if 'curriculum_level' in m]
        levels = [m['curriculum_level'] for m in all_metrics if 'curriculum_level' in m]
        cycle_counts = [m.get('cycle_count', 0) for m in all_metrics if 'curriculum_level' in m]
        level_names_data = [m.get('level_name', f"L{m['curriculum_level']}") for m in all_metrics if 'curriculum_level' in m]

        # Create hover text with cycle info
        hover_text = [f"Iter: {it}<br>Level: {ln}<br>Cycle: {cc}"
                     for it, ln, cc in zip(iterations, level_names_data, cycle_counts)]
    else:
        # Old format: current_level only
        iterations = [m['iteration'] for m in all_metrics if 'current_level' in m]
        levels = [m['current_level'] for m in all_metrics if 'current_level' in m]
        hover_text = None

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
        name='Curriculum Level',
        line=dict(color='#e67e22', width=3),
        marker=dict(size=8),
        text=hover_text,
        hovertemplate='%{text}' if hover_text else None
    ))

    # Add cycle count trace if available (Phase 3)
    if has_new_format and cycle_counts and max(cycle_counts) > 0:
        # Normalize cycle count to fit on same scale as levels
        max_level = max(levels) if levels else 5
        max_cycle = max(cycle_counts) if cycle_counts else 1
        scale_factor = max_level / max_cycle if max_cycle > 0 else 1

        scaled_cycles = [c * scale_factor for c in cycle_counts]

        fig.add_trace(go.Scatter(
            x=iterations, y=scaled_cycles,
            mode='lines',
            name='Cycle Count',
            line=dict(color='#9b59b6', width=2, dash='dash'),
            yaxis='y2',
            hovertemplate='Cycle: %{customdata}<extra></extra>',
            customdata=cycle_counts
        ))

    # Add level grid lines
    max_level = max(levels) if levels else 5
    for level in range(max_level + 1):
        fig.add_hline(y=level, line_dash="dot", line_color="#bdc3c7", opacity=0.5)

    # Update layout with dual y-axis if cycle count is present
    if has_new_format and cycle_counts and max(cycle_counts) > 0:
        fig.update_layout(
            title='Curriculum Level Progression & Cycle Count',
            xaxis_title='Iteration',
            yaxis=dict(
                title='Curriculum Level',
                tickmode='linear',
                tick0=0,
                dtick=1,
                range=[-0.5, max_level + 0.5]
            ),
            yaxis2=dict(
                title='Cycle Count',
                overlaying='y',
                side='right',
                showgrid=False
            ),
            hovermode='x unified',
            template='plotly_white',
        uirevision=False  # Prevent infinite axis growth
        )
    else:
        fig.update_layout(
            title='Curriculum Level Progression',
            xaxis_title='Iteration',
            yaxis_title='Level',
            yaxis=dict(tickmode='linear', tick0=0, dtick=1, range=[-0.5, max_level + 0.5]),
            hovermode='x unified',
            template='plotly_white',
        uirevision=False  # Prevent infinite axis growth
        )

    return fig
