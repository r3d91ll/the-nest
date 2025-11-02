#!/usr/bin/env python3
"""
BDH Live Training Monitor Template

Port 8050 - Real-time training monitoring with layer-by-layer visualizations.

This is a template for live monitoring of training experiments. It can be
configured to monitor any experiment that logs metrics to a JSONL file.

Features:
- Real-time training metrics (loss, iteration, level)
- System monitoring (GPU, CPU, RAM)
- Cross-modal alignment tracking
- Curriculum level progression
- Layer-by-layer visualizations
- README display

Usage:
    # Monitor specific experiment
    python live_monitor.py --experiment phase1_text_enrichment/liberal_education_20251101_223206

    # Auto-discover latest experiment
    python live_monitor.py --auto

    # Custom port
    python live_monitor.py --experiment my_experiment --port 8050
"""

import argparse
from pathlib import Path
from typing import Optional

import dash
from dash import dcc, html, Input, Output, State
import dash_bootstrap_components as dbc
import plotly.graph_objects as go

from components.live_metrics import (
    LiveMetricsMonitor,
    create_loss_curve,
    create_gpu_memory_chart,
    create_system_resources_chart,
    create_cross_modal_alignment_chart,
    create_level_progression_chart
)
from components.live_viz_3d import (
    BDH3DVisualizer,
    create_model_overview_card,
    MODEL_CONFIG
)

# Paths
BDH_ROOT = Path(__file__).parent.parent
EXPERIMENTS_DIR = BDH_ROOT / "experiments"

# Global configuration (set by command line args)
MONITOR_CONFIG = {
    'metrics_file': None,
    'checkpoint_path': None,
    'experiment_name': None,
    'level_names': {}
}

# Initialize metrics monitor and visualizer (will be configured in main())
metrics_monitor = None
viz_3d = None


def find_latest_experiment() -> Optional[Path]:
    """Find the most recent experiment run directory."""
    latest_run = None
    latest_time = 0

    for exp_dir in EXPERIMENTS_DIR.iterdir():
        if not exp_dir.is_dir():
            continue

        runs_dir = exp_dir / "runs"
        if runs_dir.exists():
            for run_dir in runs_dir.iterdir():
                if run_dir.is_dir():
                    metrics_file = run_dir / "metrics.jsonl"
                    if metrics_file.exists():
                        mtime = metrics_file.stat().st_mtime
                        if mtime > latest_time:
                            latest_time = mtime
                            latest_run = run_dir

    return latest_run


def create_app():
    """Create and configure the Dash app."""
    app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP], update_title=None)
    app.title = "BDH Live Monitor"

    # Layout with tabs
    app.layout = dbc.Container([
        html.Div([
            html.H1("BDH Live Training Monitor",
                    style={'textAlign': 'center', 'color': '#2c3e50', 'marginBottom': 10}),
            html.H3(id='experiment-status',
                    style={'textAlign': 'center', 'color': '#7f8c8d', 'marginTop': 0}),
        ]),

        # Quick links
        dbc.Row([
            dbc.Col([
                html.A(
                    "← Back to Gallery",
                    href="http://localhost:8051",
                    className="btn btn-sm btn-outline-secondary"
                )
            ], width=12, className="mb-3")
        ]),

        # Current level and key metrics (always visible)
        html.Div([
            html.Div([
                html.H3("Current Level", style={'textAlign': 'center', 'marginBottom': 5}),
                html.H2(id='current-level', style={'textAlign': 'center', 'color': '#3498db', 'margin': 0}),
            ], style={'width': '24%', 'display': 'inline-block', 'padding': '10px',
                     'backgroundColor': '#ecf0f1', 'margin': '5px', 'borderRadius': '5px'}),

            html.Div([
                html.H3("Iteration", style={'textAlign': 'center', 'marginBottom': 5}),
                html.H2(id='iteration-count', style={'textAlign': 'center', 'color': '#2ecc71', 'margin': 0}),
            ], style={'width': '24%', 'display': 'inline-block', 'padding': '10px',
                     'backgroundColor': '#ecf0f1', 'margin': '5px', 'borderRadius': '5px'}),

            html.Div([
                html.H3("Loss", style={'textAlign': 'center', 'marginBottom': 5}),
                html.H2(id='current-loss', style={'textAlign': 'center', 'color': '#e74c3c', 'margin': 0}),
            ], style={'width': '24%', 'display': 'inline-block', 'padding': '10px',
                     'backgroundColor': '#ecf0f1', 'margin': '5px', 'borderRadius': '5px'}),

            html.Div([
                html.H3("GPU Usage", style={'textAlign': 'center', 'marginBottom': 5}),
                html.H2(id='gpu-usage', style={'textAlign': 'center', 'color': '#9b59b6', 'margin': 0}),
            ], style={'width': '24%', 'display': 'inline-block', 'padding': '10px',
                     'backgroundColor': '#ecf0f1', 'margin': '5px', 'borderRadius': '5px'}),
        ], style={'width': '100%', 'textAlign': 'center', 'marginBottom': '20px'}),

        # Tabs for different visualizations
        dcc.Tabs(id='viz-tabs', value='tab-metrics', children=[
            # Tab 1: Training Metrics
            dcc.Tab(label='Training Metrics', value='tab-metrics', children=[
                html.Div([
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
                ], style={'padding': '20px'})
            ]),

            # Tab 2: 3D Architecture
            dcc.Tab(label='3D Architecture', value='tab-arch', children=[
                html.Div([
                    dcc.Graph(id='arch-3d', style={'height': '800px'}),
                    html.Hr(),
                    dcc.Graph(id='model-overview'),
                ], style={'padding': '20px'})
            ]),

            # Tab 3: Live Activations
            dcc.Tab(label='Live Activations', value='tab-activations', children=[
                html.Div([
                    html.H3("Type text to see activations:", style={'marginTop': '20px'}),
                    dcc.Input(
                        id='activation-input',
                        type='text',
                        placeholder='Type text here...',
                        value='hello world',
                        style={'width': '100%', 'padding': '10px', 'fontSize': '16px', 'marginBottom': '20px'}
                    ),
                    dcc.Graph(id='activation-3d', style={'height': '700px'}),
                ], style={'padding': '20px'})
            ]),

            # Tab 4: Attention Flow
            dcc.Tab(label='Attention Flow', value='tab-attention', children=[
                html.Div([
                    html.H3("Select Layer:", style={'marginTop': '20px'}),
                    dcc.Slider(
                        id='layer-selector',
                        min=0,
                        max=MODEL_CONFIG['n_layer'] - 1,
                        step=1,
                        value=0,
                        marks={i: f'L{i}' for i in range(MODEL_CONFIG['n_layer'])},
                    ),
                    dcc.Graph(id='attention-3d', style={'height': '800px', 'marginTop': '20px'}),
                ], style={'padding': '20px'})
            ]),

            # Tab 5: Neuron Details
            dcc.Tab(label='Neuron Details', value='tab-neurons', children=[
                html.Div([
                    html.H3("Layer and Neuron Range:", style={'marginTop': '20px'}),
                    dcc.Slider(
                        id='neuron-layer-selector',
                        min=0,
                        max=MODEL_CONFIG['n_layer'] - 1,
                        step=1,
                        value=0,
                        marks={i: f'L{i}' for i in range(MODEL_CONFIG['n_layer'])},
                    ),
                    dcc.Graph(id='neuron-3d', style={'height': '700px', 'marginTop': '20px'}),
                ], style={'padding': '20px'})
            ]),
        ]),

        # Auto-refresh interval
        dcc.Interval(
            id='interval-component',
            interval=5000,  # 5 seconds
            n_intervals=0
        )
    ], fluid=True, style={'margin': '20px', 'fontFamily': 'Arial, sans-serif'})

    # Callbacks
    @app.callback(
        [Output('experiment-status', 'children'),
         Output('current-level', 'children'),
         Output('iteration-count', 'children'),
         Output('current-loss', 'children'),
         Output('gpu-usage', 'children')],
        Input('interval-component', 'n_intervals')
    )
    def update_summary_stats(n):
        """Update summary statistics."""
        all_metrics, latest = metrics_monitor.get_latest_metrics()

        if not all_metrics:
            return "Waiting for training to start...", "N/A", "0", "N/A", "N/A"

        current_level = latest.get('current_level', 0)
        level_names = MONITOR_CONFIG['level_names']
        level_name = level_names.get(current_level, f"Level {current_level}")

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
        """Update loss curve."""
        all_metrics, _ = metrics_monitor.get_latest_metrics()
        return create_loss_curve(all_metrics)

    @app.callback(
        Output('cross-modal-alignment', 'figure'),
        Input('interval-component', 'n_intervals')
    )
    def update_cross_modal_alignment(n):
        """Update cross-modal alignment metrics."""
        all_metrics, _ = metrics_monitor.get_latest_metrics()
        return create_cross_modal_alignment_chart(all_metrics)

    @app.callback(
        Output('gpu-memory', 'figure'),
        Input('interval-component', 'n_intervals')
    )
    def update_gpu_memory(n):
        """Update GPU memory usage."""
        all_metrics, _ = metrics_monitor.get_latest_metrics()
        return create_gpu_memory_chart(all_metrics)

    @app.callback(
        Output('system-resources', 'figure'),
        Input('interval-component', 'n_intervals')
    )
    def update_system_resources(n):
        """Update CPU and RAM usage."""
        all_metrics, _ = metrics_monitor.get_latest_metrics()
        return create_system_resources_chart(all_metrics)

    @app.callback(
        Output('level-progression', 'figure'),
        Input('interval-component', 'n_intervals')
    )
    def update_level_progression(n):
        """Update curriculum level progression."""
        all_metrics, _ = metrics_monitor.get_latest_metrics()
        level_names = MONITOR_CONFIG['level_names']
        return create_level_progression_chart(all_metrics, level_names)

    # 3D Visualization Callbacks
    @app.callback(
        Output('arch-3d', 'figure'),
        Input('interval-component', 'n_intervals')
    )
    def update_architecture_3d(n):
        """Update 3D architecture visualization."""
        if viz_3d:
            return viz_3d.create_architecture_3d()
        return go.Figure().add_annotation(
            text="Loading 3D visualization...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )

    @app.callback(
        Output('model-overview', 'figure'),
        Input('interval-component', 'n_intervals')
    )
    def update_model_overview(n):
        """Update model overview card."""
        return create_model_overview_card(MODEL_CONFIG)

    @app.callback(
        Output('activation-3d', 'figure'),
        Input('activation-input', 'value')
    )
    def update_activation_3d(text):
        """Update activation visualization based on input text."""
        if viz_3d and text:
            return viz_3d.create_activation_3d(text)
        return go.Figure().add_annotation(
            text="Type text to see activations",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )

    @app.callback(
        Output('attention-3d', 'figure'),
        Input('layer-selector', 'value')
    )
    def update_attention_3d(layer_idx):
        """Update attention flow visualization."""
        if viz_3d:
            return viz_3d.create_attention_flow_3d(layer_idx)
        return go.Figure().add_annotation(
            text="Loading attention visualization...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )

    @app.callback(
        Output('neuron-3d', 'figure'),
        Input('neuron-layer-selector', 'value')
    )
    def update_neuron_3d(layer_idx):
        """Update neuron detail visualization."""
        if viz_3d:
            return viz_3d.create_neuron_detail_3d(layer_idx, (0, 64))
        return go.Figure().add_annotation(
            text="Loading neuron visualization...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )

    return app


def main():
    """Run the live monitor."""
    parser = argparse.ArgumentParser(description='BDH Live Training Monitor')
    parser.add_argument('--experiment', type=str, help='Experiment path (relative to experiments/)')
    parser.add_argument('--auto', action='store_true', help='Auto-discover latest experiment')
    parser.add_argument('--port', type=int, default=8050, help='Port to run on (default: 8050)')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind to (default: 0.0.0.0)')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    args = parser.parse_args()

    # Find experiment directory
    if args.auto:
        exp_dir = find_latest_experiment()
        if not exp_dir:
            print("ERROR: No experiments with metrics.jsonl found!")
            return
        print(f"Auto-discovered latest experiment: {exp_dir}")
    elif args.experiment:
        exp_dir = EXPERIMENTS_DIR / args.experiment
        if not exp_dir.exists():
            print(f"ERROR: Experiment not found: {exp_dir}")
            return
    else:
        print("ERROR: Must specify --experiment or --auto")
        return

    # Configure monitor
    metrics_file = exp_dir / "metrics.jsonl"

    # Find latest checkpoint
    checkpoint_path = None
    checkpoints = list(exp_dir.glob("checkpoint_*.pt"))
    if checkpoints:
        # Sort by iteration number
        checkpoints.sort(key=lambda p: int(p.stem.split('_')[-1]) if p.stem.split('_')[-1].isdigit() else 0)
        checkpoint_path = checkpoints[-1]  # Use latest checkpoint
        print(f"📦 Found checkpoint: {checkpoint_path.name}")
    else:
        print("⚠️  No checkpoint found - 3D visualizations will show placeholder data")

    if not metrics_file.exists():
        print(f"ERROR: metrics.jsonl not found: {metrics_file}")
        return

    global metrics_monitor, viz_3d
    metrics_monitor = LiveMetricsMonitor(metrics_file)
    viz_3d = BDH3DVisualizer(checkpoint_path)

    MONITOR_CONFIG['metrics_file'] = metrics_file
    MONITOR_CONFIG['checkpoint_path'] = checkpoint_path
    MONITOR_CONFIG['experiment_name'] = exp_dir.name

    # Default level names (can be customized per experiment)
    MONITOR_CONFIG['level_names'] = {
        0: "Level 0: Foundations (Preschool)",
        1: "Level 1: Early Literacy (Kindergarten)",
        2: "Level 2: Elementary",
        3: "Level 3: Middle School",
        4: "Level 4: High School",
        5: "Level 5: College"
    }

    # Create and run app
    app = create_app()

    print("=" * 80)
    print("BDH LIVE TRAINING MONITOR WITH 3D VISUALIZATION")
    print("=" * 80)
    print(f"🌐 Dashboard URL: http://localhost:{args.port}")
    print(f"📊 Experiment: {exp_dir.name}")
    print(f"📝 Metrics file: {metrics_file}")
    if checkpoint_path:
        print(f"📦 Checkpoint: {checkpoint_path.name}")
    print()
    print("📑 Available Tabs:")
    print("   - Training Metrics: Loss, GPU, cross-modal alignment")
    print("   - 3D Architecture: Interactive model structure")
    print("   - Live Activations: Type text to see layer activations")
    print("   - Attention Flow: Multi-head attention visualization")
    print("   - Neuron Details: Explore individual neurons")
    print("=" * 80)

    app.run(debug=args.debug, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
