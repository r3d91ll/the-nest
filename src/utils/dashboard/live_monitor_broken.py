#!/usr/bin/env python3
"""
BDH Live Training Monitor - Multi-Experiment Dashboard

Port 8050 - Real-time training monitoring with auto-discovery of experiments.

Features:
- Auto-discovery of all experiments with README.md files
- Dropdown selector to switch between experiments
- Real-time training metrics (loss, iteration, level)
- System monitoring (GPU, CPU, RAM)
- Cross-modal alignment tracking
- Curriculum level progression
- Layer-by-layer visualizations
- README display for any experiment (even without metrics)

Usage:
    # Launch dashboard (auto-discovers all experiments)
    python live_monitor.py

    # Custom port
    python live_monitor.py --port 8050

    # Debug mode
    python live_monitor.py --debug
"""

import argparse
from pathlib import Path
from typing import Optional, Dict, List, Tuple
import json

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

# Global configuration
MONITOR_CONFIG = {
    'level_names': {
        0: "Level 0: Foundations (Preschool)",
        1: "Level 1: Early Literacy (Kindergarten)",
        2: "Level 2: Elementary",
        3: "Level 3: Middle School",
        4: "Level 4: High School",
        5: "Level 5: College"
    }
}


def discover_experiments() -> List[Dict[str, str]]:
    """
    Discover all experiments with README.md files.

    Returns:
        List of experiment dicts with 'path', 'name', 'display_name', 'has_metrics'
    """
    experiments = []

    # Scan experiments directory
    for exp_dir in sorted(EXPERIMENTS_DIR.iterdir()):
        if not exp_dir.is_dir():
            continue

        # Skip certain directories
        if exp_dir.name in ['unified_analysis', '__pycache__']:
            continue

        readme_file = exp_dir / "README.md"

        if readme_file.exists():
            # Check for metrics.jsonl
            metrics_file = exp_dir / "metrics.jsonl"
            has_metrics = metrics_file.exists()

            # Extract display name from README first line
            display_name = exp_dir.name
            try:
                with open(readme_file, 'r') as f:
                    first_line = f.readline().strip()
                    if first_line.startswith('#'):
                        display_name = first_line.lstrip('#').strip()
            except Exception:
                pass

            experiments.append({
                'path': str(exp_dir.relative_to(EXPERIMENTS_DIR)),
                'name': exp_dir.name,
                'display_name': display_name,
                'has_metrics': has_metrics,
                'readme_path': str(readme_file)
            })

        # Also check runs subdirectories (e.g., phase1_text_enrichment/runs/liberal_education)
        runs_dir = exp_dir / "runs"
        if runs_dir.exists():
            for run_dir in sorted(runs_dir.iterdir()):
                if not run_dir.is_dir():
                    continue

                readme_file = run_dir / "README.md"
                if readme_file.exists():
                    metrics_file = run_dir / "metrics.jsonl"
                    has_metrics = metrics_file.exists()

                    display_name = f"{exp_dir.name} / {run_dir.name}"
                    try:
                        with open(readme_file, 'r') as f:
                            first_line = f.readline().strip()
                            if first_line.startswith('#'):
                                display_name = first_line.lstrip('#').strip()
                    except Exception:
                        pass

                    experiments.append({
                        'path': str(run_dir.relative_to(EXPERIMENTS_DIR)),
                        'name': f"{exp_dir.name}/{run_dir.name}",
                        'display_name': display_name,
                        'has_metrics': has_metrics,
                        'readme_path': str(readme_file)
                    })

    return experiments


def load_readme(experiment_path: str) -> str:
    """Load README.md content for an experiment."""
    exp_dir = EXPERIMENTS_DIR / experiment_path
    readme_file = exp_dir / "README.md"

    if readme_file.exists():
        try:
            with open(readme_file, 'r') as f:
                return f.read()
        except Exception as e:
            return f"Error loading README: {e}"

    return "No README.md found for this experiment."


def get_experiment_metrics(experiment_path: str) -> Tuple[Optional[LiveMetricsMonitor], Optional[BDH3DVisualizer]]:
    """
    Load metrics monitor and 3D visualizer for an experiment.

    Returns:
        (metrics_monitor, viz_3d) tuple, either can be None if not available
    """
    exp_dir = EXPERIMENTS_DIR / experiment_path
    metrics_file = exp_dir / "metrics.jsonl"

    metrics_monitor = None
    viz_3d = None

    if metrics_file.exists():
        metrics_monitor = LiveMetricsMonitor(metrics_file)

        # Find latest checkpoint
        checkpoint_path = None
        checkpoints = list(exp_dir.glob("checkpoint_*.pt"))
        if checkpoints:
            checkpoints.sort(key=lambda p: int(p.stem.split('_')[-1]) if p.stem.split('_')[-1].isdigit() else 0)
            checkpoint_path = checkpoints[-1]

        viz_3d = BDH3DVisualizer(checkpoint_path)

    return metrics_monitor, viz_3d


def create_app():
    """Create and configure the Dash app."""
    app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP], update_title=None)
    app.title = "BDH Live Monitor"

    # Discover experiments
    experiments = discover_experiments()

    # Default to first experiment or most recent with metrics
    default_experiment = None
    if experiments:
        # Prefer experiments with metrics
        with_metrics = [e for e in experiments if e['has_metrics']]
        if with_metrics:
            default_experiment = with_metrics[0]['path']
        else:
            default_experiment = experiments[0]['path']

    # Layout
    app.layout = dbc.Container([
        # Hidden store for selected experiment
        dcc.Store(id='selected-experiment', data=default_experiment),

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

        # Experiment Selector - PROMINENT AT TOP
        html.Div([
            html.H4("Select Experiment:", style={'marginBottom': '10px', 'color': '#34495e'}),
            dcc.Dropdown(
                id='experiment-dropdown',
                options=[
                    {
                        'label': f"{'📊 ' if e['has_metrics'] else '📝 '}{e['display_name']}",
                        'value': e['path']
                    }
                    for e in experiments
                ],
                value=default_experiment,
                clearable=False,
                style={'marginBottom': '20px', 'fontSize': '16px'}
            ),
        ], style={'padding': '15px', 'backgroundColor': '#ecf0f1', 'borderRadius': '5px', 'marginBottom': '20px'}),

        # Current level and key metrics (visible only if metrics exist)
        html.Div(id='metrics-summary', children=[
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
        dcc.Tabs(id='viz-tabs', value='tab-readme', children=[
            # Tab 0: README (always available)
            dcc.Tab(label='📝 README', value='tab-readme', children=[
                html.Div([
                    dcc.Markdown(
                        id='readme-content',
                        style={
                            'padding': '20px',
                            'backgroundColor': 'white',
                            'fontFamily': 'Georgia, serif',
                            'lineHeight': '1.6'
                        }
                    )
                ], style={'padding': '20px'})
            ]),

            # Tab 1: Training Metrics
            dcc.Tab(label='📊 Training Metrics', value='tab-metrics', children=[
                html.Div(id='metrics-tab-content')
            ]),

            # Tab 2: 3D Architecture
            dcc.Tab(label='🧊 3D Architecture', value='tab-arch', children=[
                html.Div(id='arch-tab-content')
            ]),

            # Tab 3: Live Activations
            dcc.Tab(label='⚡ Live Activations', value='tab-activations', children=[
                html.Div(id='activations-tab-content')
            ]),

            # Tab 4: Attention Flow
            dcc.Tab(label='🔀 Attention Flow', value='tab-attention', children=[
                html.Div(id='attention-tab-content')
            ]),

            # Tab 5: Neuron Details
            dcc.Tab(label='🔬 Neuron Details', value='tab-neurons', children=[
                html.Div(id='neurons-tab-content')
            ]),
        ]),

        # Auto-refresh interval
        dcc.Interval(
            id='interval-component',
            interval=5000,  # 5 seconds
            n_intervals=0
        )
    ], fluid=True, style={'margin': '20px', 'fontFamily': 'Arial, sans-serif'})

    # Callback: Update selected experiment when dropdown changes
    @app.callback(
        Output('selected-experiment', 'data'),
        Input('experiment-dropdown', 'value')
    )
    def update_selected_experiment(experiment_path):
        """Update the selected experiment in the store."""
        return experiment_path

    # Callback: Load README
    @app.callback(
        Output('readme-content', 'children'),
        Input('selected-experiment', 'data')
    )
    def update_readme(experiment_path):
        """Load and display README for selected experiment."""
        if not experiment_path:
            return "No experiment selected."
        return load_readme(experiment_path)

    # Callback: Update metrics summary
    @app.callback(
        [Output('experiment-status', 'children'),
         Output('current-level', 'children'),
         Output('iteration-count', 'children'),
         Output('current-loss', 'children'),
         Output('gpu-usage', 'children'),
         Output('metrics-summary', 'style')],
        [Input('interval-component', 'n_intervals'),
         Input('selected-experiment', 'data')]
    )
    def update_summary_stats(n, experiment_path):
        """Update summary statistics."""
        if not experiment_path:
            return "No experiment selected", "N/A", "0", "N/A", "N/A", {'display': 'none'}

        metrics_monitor, _ = get_experiment_metrics(experiment_path)

        if not metrics_monitor:
            exp_name = Path(experiment_path).name
            return (
                f"Viewing: {exp_name} (No training data yet)",
                "N/A", "0", "N/A", "N/A",
                {'display': 'none'}  # Hide metrics summary
            )

        all_metrics, latest = metrics_monitor.get_latest_metrics()

        if not all_metrics:
            exp_name = Path(experiment_path).name
            return (
                f"Viewing: {exp_name} (Waiting for training to start...)",
                "N/A", "0", "N/A", "N/A",
                {'display': 'none'}
            )

        current_level = latest.get('current_level', 0)
        level_names = MONITOR_CONFIG['level_names']
        level_name = level_names.get(current_level, f"Level {current_level}")

        iteration = latest.get('iteration', 0)
        loss = latest.get('loss', 0.0)
        gpu_util = latest.get('gpu_util', 0)
        gpu_mem_used = latest.get('gpu_mem_used', 0)
        gpu_mem_total = latest.get('gpu_mem_total', 1)

        exp_name = Path(experiment_path).name
        status = f"Training: {exp_name} ({len(all_metrics)} metrics logged)"

        return (
            status,
            level_name,
            f"{iteration:,}",
            f"{loss:.4f}",
            f"{gpu_util:.0f}% | {gpu_mem_used/1024:.1f}/{gpu_mem_total/1024:.1f} GB",
            {'width': '100%', 'textAlign': 'center', 'marginBottom': '20px'}  # Show metrics summary
        )

    # Callback: Render metrics tab content
    @app.callback(
        Output('metrics-tab-content', 'children'),
        Input('selected-experiment', 'data')
    )
    def render_metrics_tab(experiment_path):
        """Render metrics tab based on whether metrics exist."""
        if not experiment_path:
            return html.Div("No experiment selected.", style={'padding': '20px', 'textAlign': 'center'})

        metrics_monitor, _ = get_experiment_metrics(experiment_path)

        if not metrics_monitor:
            return html.Div([
                html.H3("No Training Data Yet", style={'textAlign': 'center', 'color': '#95a5a6', 'marginTop': '100px'}),
                html.P("This experiment hasn't started training yet. Metrics will appear here once training begins.",
                       style={'textAlign': 'center', 'color': '#7f8c8d'})
            ], style={'padding': '20px'})

        # Return full metrics layout
        return html.Div([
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

    # Callback: Render 3D architecture tab
    @app.callback(
        Output('arch-tab-content', 'children'),
        Input('selected-experiment', 'data')
    )
    def render_arch_tab(experiment_path):
        """Render 3D architecture tab."""
        if not experiment_path:
            return html.Div("No experiment selected.", style={'padding': '20px', 'textAlign': 'center'})

        return html.Div([
            dcc.Graph(id='arch-3d', style={'height': '800px'}),
            html.Hr(),
            dcc.Graph(id='model-overview'),
        ], style={'padding': '20px'})

    # Callback: Render activations tab
    @app.callback(
        Output('activations-tab-content', 'children'),
        Input('selected-experiment', 'data')
    )
    def render_activations_tab(experiment_path):
        """Render live activations tab."""
        if not experiment_path:
            return html.Div("No experiment selected.", style={'padding': '20px', 'textAlign': 'center'})

        return html.Div([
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

    # Callback: Render attention tab
    @app.callback(
        Output('attention-tab-content', 'children'),
        Input('selected-experiment', 'data')
    )
    def render_attention_tab(experiment_path):
        """Render attention flow tab."""
        if not experiment_path:
            return html.Div("No experiment selected.", style={'padding': '20px', 'textAlign': 'center'})

        return html.Div([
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

    # Callback: Render neurons tab
    @app.callback(
        Output('neurons-tab-content', 'children'),
        Input('selected-experiment', 'data')
    )
    def render_neurons_tab(experiment_path):
        """Render neuron details tab."""
        if not experiment_path:
            return html.Div("No experiment selected.", style={'padding': '20px', 'textAlign': 'center'})

        return html.Div([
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

    # Metrics callbacks (only fire if metrics exist)
    @app.callback(
        Output('loss-curve', 'figure'),
        [Input('interval-component', 'n_intervals'),
         Input('selected-experiment', 'data')]
    )
    def update_loss_curve(n, experiment_path):
        """Update loss curve."""
        if not experiment_path:
            return go.Figure()

        metrics_monitor, _ = get_experiment_metrics(experiment_path)
        if not metrics_monitor:
            return go.Figure()

        all_metrics, _ = metrics_monitor.get_latest_metrics()
        return create_loss_curve(all_metrics)

    @app.callback(
        Output('cross-modal-alignment', 'figure'),
        [Input('interval-component', 'n_intervals'),
         Input('selected-experiment', 'data')]
    )
    def update_cross_modal_alignment(n, experiment_path):
        """Update cross-modal alignment metrics."""
        if not experiment_path:
            return go.Figure()

        metrics_monitor, _ = get_experiment_metrics(experiment_path)
        if not metrics_monitor:
            return go.Figure()

        all_metrics, _ = metrics_monitor.get_latest_metrics()
        return create_cross_modal_alignment_chart(all_metrics)

    @app.callback(
        Output('gpu-memory', 'figure'),
        [Input('interval-component', 'n_intervals'),
         Input('selected-experiment', 'data')]
    )
    def update_gpu_memory(n, experiment_path):
        """Update GPU memory usage."""
        if not experiment_path:
            return go.Figure()

        metrics_monitor, _ = get_experiment_metrics(experiment_path)
        if not metrics_monitor:
            return go.Figure()

        all_metrics, _ = metrics_monitor.get_latest_metrics()
        return create_gpu_memory_chart(all_metrics)

    @app.callback(
        Output('system-resources', 'figure'),
        [Input('interval-component', 'n_intervals'),
         Input('selected-experiment', 'data')]
    )
    def update_system_resources(n, experiment_path):
        """Update CPU and RAM usage."""
        if not experiment_path:
            return go.Figure()

        metrics_monitor, _ = get_experiment_metrics(experiment_path)
        if not metrics_monitor:
            return go.Figure()

        all_metrics, _ = metrics_monitor.get_latest_metrics()
        return create_system_resources_chart(all_metrics)

    @app.callback(
        Output('level-progression', 'figure'),
        [Input('interval-component', 'n_intervals'),
         Input('selected-experiment', 'data')]
    )
    def update_level_progression(n, experiment_path):
        """Update curriculum level progression."""
        if not experiment_path:
            return go.Figure()

        metrics_monitor, _ = get_experiment_metrics(experiment_path)
        if not metrics_monitor:
            return go.Figure()

        all_metrics, _ = metrics_monitor.get_latest_metrics()
        level_names = MONITOR_CONFIG['level_names']
        return create_level_progression_chart(all_metrics, level_names)

    # 3D Visualization Callbacks
    @app.callback(
        Output('arch-3d', 'figure'),
        [Input('interval-component', 'n_intervals'),
         Input('selected-experiment', 'data')]
    )
    def update_architecture_3d(n, experiment_path):
        """Update 3D architecture visualization."""
        if not experiment_path:
            return go.Figure()

        _, viz_3d = get_experiment_metrics(experiment_path)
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
        [Input('activation-input', 'value'),
         Input('selected-experiment', 'data')]
    )
    def update_activation_3d(text, experiment_path):
        """Update activation visualization based on input text."""
        if not experiment_path or not text:
            return go.Figure().add_annotation(
                text="Type text to see activations",
                xref="paper", yref="paper",
                x=0.5, y=0.5, showarrow=False
            )

        _, viz_3d = get_experiment_metrics(experiment_path)
        if viz_3d:
            return viz_3d.create_activation_3d(text)
        return go.Figure().add_annotation(
            text="No checkpoint available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )

    @app.callback(
        Output('attention-3d', 'figure'),
        [Input('layer-selector', 'value'),
         Input('selected-experiment', 'data')]
    )
    def update_attention_3d(layer_idx, experiment_path):
        """Update attention flow visualization."""
        if not experiment_path:
            return go.Figure()

        _, viz_3d = get_experiment_metrics(experiment_path)
        if viz_3d:
            return viz_3d.create_attention_flow_3d(layer_idx)
        return go.Figure().add_annotation(
            text="Loading attention visualization...",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False
        )

    @app.callback(
        Output('neuron-3d', 'figure'),
        [Input('neuron-layer-selector', 'value'),
         Input('selected-experiment', 'data')]
    )
    def update_neuron_3d(layer_idx, experiment_path):
        """Update neuron detail visualization."""
        if not experiment_path:
            return go.Figure()

        _, viz_3d = get_experiment_metrics(experiment_path)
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
    parser = argparse.ArgumentParser(description='BDH Live Training Monitor - Multi-Experiment Dashboard')
    parser.add_argument('--port', type=int, default=8050, help='Port to run on (default: 8050)')
    parser.add_argument('--host', type=str, default='0.0.0.0', help='Host to bind to (default: 0.0.0.0)')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')
    args = parser.parse_args()

    # Discover experiments
    experiments = discover_experiments()

    print("=" * 80)
    print("BDH LIVE TRAINING MONITOR - MULTI-EXPERIMENT DASHBOARD")
    print("=" * 80)
    print(f"🌐 Dashboard URL: http://localhost:{args.port}")
    print()
    print(f"📁 Discovered {len(experiments)} experiments:")

    with_metrics = 0
    without_metrics = 0
    for exp in experiments[:10]:  # Show first 10
        status = "📊" if exp['has_metrics'] else "📝"
        print(f"   {status} {exp['display_name']}")
        if exp['has_metrics']:
            with_metrics += 1
        else:
            without_metrics += 1

    if len(experiments) > 10:
        print(f"   ... and {len(experiments) - 10} more")

    print()
    print(f"📊 {with_metrics} with training data")
    print(f"📝 {without_metrics} with README only")
    print()
    print("📑 Features:")
    print("   - Dropdown selector to switch between experiments")
    print("   - README display for ALL experiments")
    print("   - Training metrics (when available)")
    print("   - 3D architecture visualization")
    print("   - Live activations, attention flow, neuron details")
    print("=" * 80)

    # Create and run app
    app = create_app()
    app.run(debug=args.debug, host=args.host, port=args.port)


if __name__ == '__main__':
    main()
