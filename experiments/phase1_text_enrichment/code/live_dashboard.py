#!/usr/bin/env python3
"""
Live Dashboard for Liberal Education Curriculum Experiment

Monitors:
- Training metrics (loss, iteration)
- Cross-modal alignment by layer
- Curriculum level progression
- System metrics (GPU, memory)
- README display
- Level advancement events

Port: 8051 (8050 is used by reasoning_engine)
"""

import json
import time
from pathlib import Path
from collections import deque
from typing import Dict, List, Tuple
import subprocess

import dash
from dash import dcc, html, Input, Output
import plotly.graph_objs as go
import psutil

# Paths
PROJECT_ROOT = Path(__file__).parent.parent
METRICS_FILE = PROJECT_ROOT / "metrics.jsonl"
README_FILE = PROJECT_ROOT / "README.md"
FIGURES_DIR = PROJECT_ROOT / "runs" / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Initialize Dash app
app = dash.Dash(__name__, update_title=None)
app.title = "Liberal Education - Live Monitor"

# Data cache
metrics_cache = deque(maxlen=10000)
last_read_line = 0

# Curriculum level names
LEVEL_NAMES = {
    0: "Level 0: Foundations (Preschool)",
    1: "Level 1: Early Literacy (Kindergarten)",
    2: "Level 2: Elementary",
    3: "Level 3: Middle School",
    4: "Level 4: High School",
    5: "Level 5: College"
}

def get_gpu_metrics() -> Dict[str, float]:
    """Get GPU utilization and memory"""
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
    except:
        pass
    return {'gpu_util': 0, 'gpu_mem_used': 0, 'gpu_mem_total': 1}

def get_system_metrics() -> Dict[str, float]:
    """Get CPU and RAM metrics"""
    return {
        'cpu_percent': psutil.cpu_percent(interval=None),
        'ram_percent': psutil.virtual_memory().percent,
        'ram_used_gb': psutil.virtual_memory().used / (1024**3),
        'ram_total_gb': psutil.virtual_memory().total / (1024**3)
    }

def load_metrics() -> List[Dict]:
    """Load new metrics from JSONL file"""
    global last_read_line, metrics_cache

    if not METRICS_FILE.exists():
        return []

    new_metrics = []
    with open(METRICS_FILE, 'r') as f:
        for i, line in enumerate(f):
            if i < last_read_line:
                continue
            try:
                metric = json.loads(line.strip())
                new_metrics.append(metric)
                metrics_cache.append(metric)
                last_read_line = i + 1
            except json.JSONDecodeError:
                continue

    return new_metrics

def get_latest_metrics() -> Tuple[List[Dict], Dict]:
    """Get all metrics and latest values"""
    load_metrics()

    all_metrics = list(metrics_cache)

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

# Layout
app.layout = html.Div([
    html.Div([
        html.H1("Liberal Education Curriculum - Live Monitor",
                style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': 10}),
        html.H3(id='experiment-status',
                style={'textAlign': 'center', 'color': '#7f8c8d', 'marginTop': 0}),
    ]),

    # Current level and key metrics
    html.Div([
        html.Div([
            html.H3("Current Level", style={'textAlign': 'center', 'marginBottom': 5}),
            html.H2(id='current-level', style={'textAlign': 'center', 'color': '#3498db', 'margin': 0}),
        ], style={'width': '24%', 'display': 'inline-block', 'padding': '10px', 'backgroundColor': '#ecf0f1', 'margin': '5px', 'borderRadius': '5px'}),

        html.Div([
            html.H3("Iteration", style={'textAlign': 'center', 'marginBottom': 5}),
            html.H2(id='iteration-count', style={'textAlign': 'center', 'color': '#2ecc71', 'margin': 0}),
        ], style={'width': '24%', 'display': 'inline-block', 'padding': '10px', 'backgroundColor': '#ecf0f1', 'margin': '5px', 'borderRadius': '5px'}),

        html.Div([
            html.H3("Loss", style={'textAlign': 'center', 'marginBottom': 5}),
            html.H2(id='current-loss', style={'textAlign': 'center', 'color': '#e74c3c', 'margin': 0}),
        ], style={'width': '24%', 'display': 'inline-block', 'padding': '10px', 'backgroundColor': '#ecf0f1', 'margin': '5px', 'borderRadius': '5px'}),

        html.Div([
            html.H3("GPU Usage", style={'textAlign': 'center', 'marginBottom': 5}),
            html.H2(id='gpu-usage', style={'textAlign': 'center', 'color': '#9b59b6', 'margin': 0}),
        ], style={'width': '24%', 'display': 'inline-block', 'padding': '10px', 'backgroundColor': '#ecf0f1', 'margin': '5px', 'borderRadius': '5px'}),
    ], style={'width': '100%', 'textAlign': 'center'}),

    # Training metrics row
    html.Div([
        html.Div([
            dcc.Graph(id='loss-curve'),
        ], style={'width': '50%', 'display': 'inline-block'}),

        html.Div([
            dcc.Graph(id='cross-modal-alignment'),
        ], style={'width': '50%', 'display': 'inline-block'}),
    ]),

    # System metrics row
    html.Div([
        html.Div([
            dcc.Graph(id='gpu-memory'),
        ], style={'width': '50%', 'display': 'inline-block'}),

        html.Div([
            dcc.Graph(id='system-resources'),
        ], style={'width': '50%', 'display': 'inline-block'}),
    ]),

    # Level progression
    html.Div([
        dcc.Graph(id='level-progression'),
    ]),

    # README section
    html.Div([
        html.H2("Experiment Documentation", style={'borderBottom': '2px solid #34495e', 'paddingBottom': '10px'}),
        dcc.Markdown(id='readme-content', style={
            'backgroundColor': '#f8f9fa',
            'padding': '20px',
            'borderRadius': '5px',
            'fontFamily': 'monospace',
            'fontSize': '14px'
        }),
    ], style={'margin': '20px'}),

    # Auto-refresh interval
    dcc.Interval(
        id='interval-component',
        interval=5000,  # 5 seconds
        n_intervals=0
    )
], style={'margin': '20px', 'fontFamily': 'Arial, sans-serif'})

@app.callback(
    [Output('experiment-status', 'children'),
     Output('current-level', 'children'),
     Output('iteration-count', 'children'),
     Output('current-loss', 'children'),
     Output('gpu-usage', 'children')],
    Input('interval-component', 'n_intervals')
)
def update_summary_stats(n):
    """Update summary statistics"""
    all_metrics, latest = get_latest_metrics()

    if not all_metrics:
        return "Waiting for training to start...", "N/A", "0", "N/A", "N/A"

    current_level = latest.get('current_level', 0)
    level_name = LEVEL_NAMES.get(current_level, f"Level {current_level}")

    iteration = latest.get('iteration', 0)
    loss = latest.get('loss', 0.0)
    gpu_util = latest.get('gpu_util', 0)
    gpu_mem_used = latest.get('gpu_mem_used', 0)
    gpu_mem_total = latest.get('gpu_mem_total', 1)

    status = f"Training in progress... ({len(all_metrics)} metrics logged)"

    return (
        status,
        level_name,
        f"{iteration:,}",
        f"{loss:.4f}",
        f"{gpu_util:.0f}% | {gpu_mem_used/1024:.1f}/{gpu_mem_total/1024:.1f} GB"
    )

@app.callback(
    Output('loss-curve', 'figure'),
    Input('interval-component', 'n_intervals')
)
def update_loss_curve(n):
    """Update loss curve"""
    all_metrics, _ = get_latest_metrics()

    if not all_metrics:
        return go.Figure().add_annotation(text="Waiting for data...", xref="paper", yref="paper",
                                         x=0.5, y=0.5, showarrow=False, font=dict(size=20))

    iterations = [m['iteration'] for m in all_metrics if 'loss' in m]
    losses = [m['loss'] for m in all_metrics if 'loss' in m]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=iterations, y=losses, mode='lines', name='Loss',
                            line=dict(color='#e74c3c', width=2)))

    fig.update_layout(
        title='Training Loss',
        xaxis_title='Iteration',
        yaxis_title='Loss',
        hovermode='x unified',
        template='plotly_white'
    )

    return fig

@app.callback(
    Output('cross-modal-alignment', 'figure'),
    Input('interval-component', 'n_intervals')
)
def update_cross_modal_alignment(n):
    """Update cross-modal alignment metrics"""
    all_metrics, latest = get_latest_metrics()

    if not all_metrics:
        return go.Figure().add_annotation(text="Waiting for convergence data...", xref="paper", yref="paper",
                                         x=0.5, y=0.5, showarrow=False, font=dict(size=20))

    # Extract alignment metrics
    alignment_data = {}
    for metric_name in ['image_audio_L2', 'image_audio_L3', 'text_image_L2', 'text_audio_L2', 'all_three_L3']:
        values = [m.get(metric_name) for m in all_metrics if metric_name in m]
        iterations = [m['iteration'] for m in all_metrics if metric_name in m]
        if values:
            alignment_data[metric_name] = (iterations, values)

    fig = go.Figure()

    colors = {'image_audio_L2': '#3498db', 'image_audio_L3': '#2980b9',
              'text_image_L2': '#2ecc71', 'text_audio_L2': '#27ae60', 'all_three_L3': '#e74c3c'}

    for name, (iters, vals) in alignment_data.items():
        fig.add_trace(go.Scatter(x=iters, y=vals, mode='lines', name=name,
                                line=dict(color=colors.get(name, '#95a5a6'), width=2)))

    fig.update_layout(
        title='Cross-Modal Alignment by Layer',
        xaxis_title='Iteration',
        yaxis_title='Alignment Score',
        hovermode='x unified',
        template='plotly_white',
        legend=dict(x=1.05, y=1)
    )

    return fig

@app.callback(
    Output('gpu-memory', 'figure'),
    Input('interval-component', 'n_intervals')
)
def update_gpu_memory(n):
    """Update GPU memory usage"""
    all_metrics, _ = get_latest_metrics()

    if not all_metrics:
        return go.Figure().add_annotation(text="Waiting for data...", xref="paper", yref="paper",
                                         x=0.5, y=0.5, showarrow=False, font=dict(size=20))

    iterations = [m['iteration'] for m in all_metrics if 'gpu_mem_used' in m]
    mem_used = [m['gpu_mem_used'] / 1024 for m in all_metrics if 'gpu_mem_used' in m]  # Convert to GB
    mem_total = [m.get('gpu_mem_total', 48000) / 1024 for m in all_metrics if 'gpu_mem_used' in m]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=iterations, y=mem_used, mode='lines', name='Used',
                            line=dict(color='#9b59b6', width=2), fill='tozeroy'))
    if mem_total:
        fig.add_hline(y=mem_total[0], line_dash="dash", line_color="#7f8c8d",
                     annotation_text=f"Total: {mem_total[0]:.1f} GB")

    fig.update_layout(
        title='GPU Memory Usage',
        xaxis_title='Iteration',
        yaxis_title='Memory (GB)',
        hovermode='x unified',
        template='plotly_white'
    )

    return fig

@app.callback(
    Output('system-resources', 'figure'),
    Input('interval-component', 'n_intervals')
)
def update_system_resources(n):
    """Update CPU and RAM usage"""
    all_metrics, _ = get_latest_metrics()

    if not all_metrics:
        return go.Figure().add_annotation(text="Waiting for data...", xref="paper", yref="paper",
                                         x=0.5, y=0.5, showarrow=False, font=dict(size=20))

    iterations = [m['iteration'] for m in all_metrics if 'cpu_percent' in m]
    cpu = [m['cpu_percent'] for m in all_metrics if 'cpu_percent' in m]
    ram = [m['ram_percent'] for m in all_metrics if 'ram_percent' in m]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=iterations, y=cpu, mode='lines', name='CPU %',
                            line=dict(color='#3498db', width=2)))
    fig.add_trace(go.Scatter(x=iterations, y=ram, mode='lines', name='RAM %',
                            line=dict(color='#2ecc71', width=2)))

    fig.update_layout(
        title='System Resources',
        xaxis_title='Iteration',
        yaxis_title='Utilization (%)',
        hovermode='x unified',
        template='plotly_white',
        yaxis=dict(range=[0, 100])
    )

    return fig

@app.callback(
    Output('level-progression', 'figure'),
    Input('interval-component', 'n_intervals')
)
def update_level_progression(n):
    """Update curriculum level progression"""
    all_metrics, _ = get_latest_metrics()

    if not all_metrics:
        return go.Figure().add_annotation(text="Waiting for level data...", xref="paper", yref="paper",
                                         x=0.5, y=0.5, showarrow=False, font=dict(size=20))

    iterations = [m['iteration'] for m in all_metrics if 'current_level' in m]
    levels = [m['current_level'] for m in all_metrics if 'current_level' in m]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=iterations, y=levels, mode='lines+markers', name='Level',
                            line=dict(color='#e67e22', width=3), marker=dict(size=8)))

    # Add level names as annotations
    for level in range(6):
        fig.add_hline(y=level, line_dash="dot", line_color="#bdc3c7", opacity=0.5)

    fig.update_layout(
        title='Curriculum Level Progression',
        xaxis_title='Iteration',
        yaxis_title='Level',
        yaxis=dict(tickmode='linear', tick0=0, dtick=1, range=[-0.5, 5.5]),
        hovermode='x unified',
        template='plotly_white'
    )

    return fig

@app.callback(
    Output('readme-content', 'children'),
    Input('interval-component', 'n_intervals')
)
def update_readme(n):
    """Display experiment README"""
    if README_FILE.exists():
        try:
            content = README_FILE.read_text()
            return content
        except Exception as e:
            return f"Error loading README: {e}"
    return "README.md not found"

if __name__ == '__main__':
    print("="*80)
    print("LIBERAL EDUCATION CURRICULUM - LIVE DASHBOARD")
    print("="*80)
    print(f"📊 Dashboard URL: http://localhost:8051")
    print(f"📝 Metrics file: {METRICS_FILE}")
    print(f"📄 README file: {README_FILE}")
    print("="*80)

    app.run(debug=False, host='0.0.0.0', port=8051)
