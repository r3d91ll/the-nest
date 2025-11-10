"""
Experiment Detail Page

3-tab view for each experiment:
1. Documentation - EXPERIMENT_NOTES.md rendering
2. Live Monitor - Real-time or historical metrics
3. Model Card - Architecture, datasets, lineage
"""

from pathlib import Path
import json
from typing import Optional, Dict, List

import dash
from dash import html, callback, Input, Output, dcc, State
import dash_bootstrap_components as dbc
from dash.exceptions import PreventUpdate
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Import components
import sys
from pathlib import Path as PathlibPath
sys.path.insert(0, str(PathlibPath(__file__).parent.parent))
from components.checkpoint_analyzer import CheckpointAnalyzer
from components.live_3d_viewer import Live3DViewer, create_3d_viewer_content
from components.live_metrics import (
    create_loss_curve,
    create_gpu_memory_chart,
    create_system_resources_chart,
    create_cross_modal_alignment_chart,
    create_level_progression_chart,
    create_gradient_norm_chart,
    create_gpu_temperature_chart,
    create_gpu_power_chart,
    create_gpu_utilization_chart,
    create_learning_rate_chart,
    create_convergence_chart,
    create_bdh_metrics_chart,
    create_layer_activations_chart,
    create_active_neurons_chart,
    create_phase_progression_chart
)
from components.grokking_metrics import (
    GrokkingMetricsVisualizer,
    detect_gap_collapse,
    detect_plateau_drop,
    detect_sustained_improvement,
    detect_cross_modal_transfer,
    detect_statistical_stability
)
from components.inference_tab import create_inference_tab

# Register this page with path parameter
dash.register_page(__name__, path_template='/experiment/<experiment_name>', title='Experiment Detail')

# Paths
BDH_ROOT = Path(__file__).parent.parent.parent.parent.parent
EXPERIMENTS_DIR = BDH_ROOT / "experiments"


def load_readme(experiment_path: Path) -> Optional[str]:
    """Load EXPERIMENT_NOTES.md from experiment directory."""
    readme_path = experiment_path / "EXPERIMENT_NOTES.md"
    if readme_path.exists():
        try:
            with open(readme_path, 'r', encoding='utf-8') as f:
                return f.read()
        except Exception as e:
            return f"Error loading EXPERIMENT_NOTES.md: {e}"
    return None


def load_config(run_path: Path) -> Optional[Dict]:
    """Load config.json from run directory."""
    config_path = run_path / "config.json"
    if config_path.exists():
        try:
            with open(config_path, 'r') as f:
                return json.load(f)
        except Exception as e:
            return None
    return None


def get_latest_run(experiment_path: Path) -> Optional[Path]:
    """Get the most recent run directory."""
    runs_dir = experiment_path / "runs"
    if not runs_dir.exists():
        return None

    runs = sorted([d for d in runs_dir.iterdir() if d.is_dir()], reverse=True)
    return runs[0] if runs else None


def get_experiment_metadata(experiment_path: Path) -> Dict:
    """Extract experiment metadata."""
    metadata = {
        'name': experiment_path.name,
        'path': experiment_path,
        'has_readme': (experiment_path / "EXPERIMENT_NOTES.md").exists(),
        'runs': [],
        'latest_run': None,
        'config': None,
        'status': 'DESIGN_ONLY'
    }

    latest_run = get_latest_run(experiment_path)
    if latest_run:
        metadata['latest_run'] = latest_run
        metadata['config'] = load_config(latest_run)
        metadata['status'] = 'COMPLETED'

        # Check if running
        metrics_file = latest_run / "metrics.jsonl"
        if metrics_file.exists():
            import time
            mtime = metrics_file.stat().st_mtime
            age_seconds = time.time() - mtime
            if age_seconds < 300:  # 5 minutes
                metadata['status'] = 'RUNNING'

    runs_dir = experiment_path / "runs"
    if runs_dir.exists():
        metadata['runs'] = [d.name for d in sorted(runs_dir.iterdir(), reverse=True) if d.is_dir()]

    return metadata


def create_documentation_tab(experiment_path: Path) -> html.Div:
    """Create the Documentation tab content."""
    readme_content = load_readme(experiment_path)

    if not readme_content:
        return dbc.Alert([
            html.H5("No Documentation Found", className="alert-heading"),
            html.P("This experiment does not have an EXPERIMENT_NOTES.md file yet."),
            html.Hr(),
            html.P("Create an EXPERIMENT_NOTES.md in the experiment directory to document the hypothesis, methodology, and expected outcomes.")
        ], color="warning")

    return html.Div([
        dbc.Card([
            dbc.CardBody([
                dcc.Markdown(
                    readme_content,
                    className="markdown-body",
                    style={
                        'maxHeight': '800px',
                        'overflowY': 'auto',
                        'padding': '20px'
                    }
                )
            ])
        ])
    ])


def load_metrics_data(metrics_file: Path, max_points: int = 10000) -> List[Dict]:
    """Load and parse metrics from JSONL file (limited to most recent points)."""
    metrics = []
    try:
        with open(metrics_file, 'r') as f:
            for line in f:
                try:
                    metrics.append(json.loads(line.strip()))
                except json.JSONDecodeError:
                    continue

        # Limit to most recent max_points to prevent memory issues and infinite chart growth
        if len(metrics) > max_points:
            metrics = metrics[-max_points:]

    except Exception as e:
        print(f"Error loading metrics: {e}")
    return metrics


def create_metrics_charts(metrics_data: List[Dict]) -> List:
    """Create visualization charts from metrics data."""
    if not metrics_data:
        return [html.P("No metrics data available", className="text-muted")]

    # Extract data (build x and y together with same filter to ensure alignment!)
    loss_iterations = [m.get('iteration', 0) for m in metrics_data if 'loss' in m]
    losses = [m.get('loss') for m in metrics_data if 'loss' in m]

    lr_iterations = [m.get('iteration', 0) for m in metrics_data if 'lr' in m]
    lrs = [m.get('lr') for m in metrics_data if 'lr' in m]

    conv_iterations = [m.get('iteration', 0) for m in metrics_data if 'convergence_pct' in m]
    convergence_pcts = [m.get('convergence_pct', 0) for m in metrics_data if 'convergence_pct' in m]

    gpu_util_iterations = [m.get('iteration', 0) for m in metrics_data if 'gpu_util' in m]
    gpu_utils = [m.get('gpu_util') for m in metrics_data if 'gpu_util' in m]

    gpu_mem_iterations = [m.get('iteration', 0) for m in metrics_data if 'gpu_mem_used' in m]
    gpu_mems = [m.get('gpu_mem_used') for m in metrics_data if 'gpu_mem_used' in m]

    # Extract layer activations
    layer_activations = [m.get('layer_activations') for m in metrics_data if 'layer_activations' in m]

    charts = []

    # Training Loss Chart
    if losses:
        loss_fig = go.Figure()
        loss_fig.add_trace(go.Scatter(
            x=loss_iterations,
            y=losses,
            mode='lines',
            name='Training Loss',
            line=dict(color='#e74c3c', width=2)
        ))
        loss_fig.update_layout(
            title="Training Loss Over Time",
            xaxis_title="Iteration",
            yaxis_title="Loss",
            template="plotly_white",
            height=400,
            hovermode='x unified'
        )
        charts.append(dcc.Graph(figure=loss_fig, className="mb-4"))

    # Convergence Percentage Chart
    if convergence_pcts and any(c > 0 for c in convergence_pcts):
        conv_fig = go.Figure()
        conv_fig.add_trace(go.Scatter(
            x=conv_iterations,
            y=convergence_pcts,
            mode='lines',
            name='Convergence %',
            line=dict(color='#2ecc71', width=2),
            fill='tozeroy'
        ))
        # Add 90% threshold line
        conv_fig.add_hline(
            y=90,
            line_dash="dash",
            line_color="red",
            annotation_text="90% Auto-stop",
            annotation_position="right"
        )
        conv_fig.update_layout(
            title="Convergence Progress",
            xaxis_title="Iteration",
            yaxis_title="Convergence %",
            template="plotly_white",
            height=400,
            hovermode='x unified',
            yaxis=dict(range=[0, 100])
        )
        charts.append(dcc.Graph(figure=conv_fig, className="mb-4"))

    # Layer Activation Heatmap
    if layer_activations:
        # Get iterations where we have activation data
        act_iters = [m.get('iteration', 0) for m in metrics_data if 'layer_activations' in m]

        # Extract layer-wise statistics
        # Determine number of layers from first entry
        first_act = layer_activations[0]
        layer_names = sorted(first_act.keys()) if first_act else []

        if layer_names:
            # Create subplots for mean, max, and sparsity
            act_fig = make_subplots(
                rows=3, cols=1,
                subplot_titles=("Mean Activation by Layer", "Max Activation by Layer", "Sparsity % by Layer"),
                vertical_spacing=0.1,
                row_heights=[0.33, 0.33, 0.34]
            )

            # Plot each layer
            for layer_name in layer_names:
                means = [act[layer_name]['mean'] for act in layer_activations if layer_name in act]
                maxes = [act[layer_name]['max'] for act in layer_activations if layer_name in act]
                sparsities = [act[layer_name]['sparsity'] for act in layer_activations if layer_name in act]

                # Mean activations
                act_fig.add_trace(
                    go.Scatter(
                        x=act_iters[:len(means)],
                        y=means,
                        mode='lines',
                        name=f'{layer_name} Mean',
                        line=dict(width=2)
                    ),
                    row=1, col=1
                )

                # Max activations
                act_fig.add_trace(
                    go.Scatter(
                        x=act_iters[:len(maxes)],
                        y=maxes,
                        mode='lines',
                        name=f'{layer_name} Max',
                        line=dict(width=2),
                        showlegend=False
                    ),
                    row=2, col=1
                )

                # Sparsity
                act_fig.add_trace(
                    go.Scatter(
                        x=act_iters[:len(sparsities)],
                        y=sparsities,
                        mode='lines',
                        name=f'{layer_name} Sparsity',
                        line=dict(width=2),
                        showlegend=False
                    ),
                    row=3, col=1
                )

            act_fig.update_xaxes(title_text="Iteration", row=3, col=1)
            act_fig.update_yaxes(title_text="Activation", row=1, col=1)
            act_fig.update_yaxes(title_text="Activation", row=2, col=1)
            act_fig.update_yaxes(title_text="Sparsity %", row=3, col=1)

            act_fig.update_layout(
                template="plotly_white",
                height=900,
                hovermode='x unified',
                title="Layer-wise Activation Statistics (Sampled every 50 iterations)"
            )
            charts.append(dcc.Graph(figure=act_fig, className="mb-4"))

            # Layer 0 Spotlight - Critical for hierarchical experiments
            if 'L0' in layer_names:
                l0_fig = make_subplots(
                    rows=2, cols=2,
                    subplot_titles=(
                        "Layer 0 Mean Activation (Primitive Formation)",
                        "Layer 0 vs Other Layers (Mean)",
                        "Layer 0 Sparsity % (Constraint Effect)",
                        "Layer 0 Max Activation (Peak Activity)"
                    ),
                    specs=[[{"secondary_y": False}, {"secondary_y": False}],
                           [{"secondary_y": False}, {"secondary_y": False}]],
                    vertical_spacing=0.15,
                    horizontal_spacing=0.12
                )

                l0_means = [act['L0']['mean'] for act in layer_activations if 'L0' in act]
                l0_maxes = [act['L0']['max'] for act in layer_activations if 'L0' in act]
                l0_sparsities = [act['L0']['sparsity'] for act in layer_activations if 'L0' in act]

                # Row 1, Col 1: Layer 0 mean over time (large, emphasized)
                l0_fig.add_trace(
                    go.Scatter(
                        x=act_iters[:len(l0_means)],
                        y=l0_means,
                        mode='lines',
                        name='L0 Mean',
                        line=dict(color='#e74c3c', width=3),
                        fill='tozeroy',
                        fillcolor='rgba(231, 76, 60, 0.2)'
                    ),
                    row=1, col=1
                )

                # Row 1, Col 2: L0 vs all other layers
                l0_fig.add_trace(
                    go.Scatter(
                        x=act_iters[:len(l0_means)],
                        y=l0_means,
                        mode='lines',
                        name='L0',
                        line=dict(color='#e74c3c', width=3)
                    ),
                    row=1, col=2
                )
                for layer_name in layer_names:
                    if layer_name != 'L0':
                        means = [act[layer_name]['mean'] for act in layer_activations if layer_name in act]
                        l0_fig.add_trace(
                            go.Scatter(
                                x=act_iters[:len(means)],
                                y=means,
                                mode='lines',
                                name=layer_name,
                                line=dict(width=1.5),
                                opacity=0.6
                            ),
                            row=1, col=2
                        )

                # Row 2, Col 1: Layer 0 sparsity (shows constraint effectiveness)
                l0_fig.add_trace(
                    go.Scatter(
                        x=act_iters[:len(l0_sparsities)],
                        y=l0_sparsities,
                        mode='lines',
                        name='L0 Sparsity',
                        line=dict(color='#9b59b6', width=3),
                        fill='tozeroy',
                        fillcolor='rgba(155, 89, 182, 0.2)'
                    ),
                    row=2, col=1
                )

                # Row 2, Col 2: Layer 0 max activation
                l0_fig.add_trace(
                    go.Scatter(
                        x=act_iters[:len(l0_maxes)],
                        y=l0_maxes,
                        mode='lines',
                        name='L0 Max',
                        line=dict(color='#f39c12', width=3),
                        fill='tozeroy',
                        fillcolor='rgba(243, 156, 18, 0.2)'
                    ),
                    row=2, col=2
                )

                l0_fig.update_xaxes(title_text="Iteration", row=2, col=1)
                l0_fig.update_xaxes(title_text="Iteration", row=2, col=2)
                l0_fig.update_yaxes(title_text="Mean Activation", row=1, col=1)
                l0_fig.update_yaxes(title_text="Mean Activation", row=1, col=2)
                l0_fig.update_yaxes(title_text="Sparsity %", row=2, col=1)
                l0_fig.update_yaxes(title_text="Max Activation", row=2, col=2)

                l0_fig.update_layout(
                    template="plotly_white",
                    height=800,
                    showlegend=True,
                    title_text="<b>Layer 0 Primitive Formation Analysis</b> (256-Neuron Constraint)",
                    title_font_size=16
                )

                charts.insert(0, dcc.Graph(figure=l0_fig, className="mb-4"))  # Put first!

            # 3D Layer Activation Heatmap
            # Create a 3D surface showing layer activations over time
            if len(layer_names) > 0 and len(act_iters) > 10:
                # Build matrix: layers x iterations
                layer_means_matrix = []
                for layer_name in layer_names:
                    means = [act[layer_name]['mean'] for act in layer_activations if layer_name in act]
                    layer_means_matrix.append(means)

                # Create 3D surface
                viz_3d = go.Figure(data=[go.Surface(
                    z=layer_means_matrix,
                    x=act_iters[:len(layer_means_matrix[0])],
                    y=[int(ln[1:]) for ln in layer_names],  # Extract layer number from "L0", "L1", etc.
                    colorscale='Viridis',
                    colorbar=dict(title="Mean Activation"),
                    hovertemplate='Layer: %{y}<br>Iteration: %{x}<br>Activation: %{z:.4f}<extra></extra>'
                )])

                viz_3d.update_layout(
                    title="3D Layer Activation Landscape",
                    scene=dict(
                        xaxis_title="Iteration",
                        yaxis_title="Layer",
                        zaxis_title="Mean Activation",
                        camera=dict(
                            eye=dict(x=1.5, y=1.5, z=1.3)
                        )
                    ),
                    template="plotly_white",
                    height=600
                )
                charts.append(dcc.Graph(figure=viz_3d, className="mb-4"))

    # GPU Utilization & Memory Charts
    if gpu_utils and gpu_mems:
        gpu_fig = make_subplots(
            rows=2, cols=1,
            subplot_titles=("GPU Utilization (%)", "GPU Memory (MB)"),
            vertical_spacing=0.12
        )

        gpu_fig.add_trace(
            go.Scatter(
                x=gpu_util_iterations,
                y=gpu_utils,
                mode='lines',
                name='GPU Util',
                line=dict(color='#3498db', width=2)
            ),
            row=1, col=1
        )

        gpu_fig.add_trace(
            go.Scatter(
                x=gpu_mem_iterations,
                y=gpu_mems,
                mode='lines',
                name='GPU Mem',
                line=dict(color='#2ecc71', width=2),
                fill='tozeroy'
            ),
            row=2, col=1
        )

        gpu_fig.update_xaxes(title_text="Iteration", row=2, col=1)
        gpu_fig.update_yaxes(title_text="%", row=1, col=1)
        gpu_fig.update_yaxes(title_text="MB", row=2, col=1)

        gpu_fig.update_layout(
            template="plotly_white",
            height=600,
            showlegend=False,
            hovermode='x unified'
        )
        charts.append(dcc.Graph(figure=gpu_fig, className="mb-4"))

    # Summary stats
    if losses and loss_iterations:
        latest_loss = losses[-1]
        latest_iter = loss_iterations[-1]
        min_loss = min(losses)
        avg_loss = sum(losses) / len(losses)

        summary = dbc.Card([
            dbc.CardBody([
                html.H6("Training Summary", className="mb-3"),
                dbc.Row([
                    dbc.Col([
                        html.P([html.Strong("Latest Loss: "), f"{latest_loss:.6f}"], className="mb-2"),
                        html.P([html.Strong("Min Loss: "), f"{min_loss:.6f}"], className="mb-2"),
                    ], md=6),
                    dbc.Col([
                        html.P([html.Strong("Iterations: "), f"{latest_iter:,}"], className="mb-2"),
                        html.P([html.Strong("Avg Loss: "), f"{avg_loss:.6f}"], className="mb-2"),
                    ], md=6),
                ])
            ])
        ], className="mb-4")
        charts.insert(0, summary)

    return charts


def create_grokking_content(metrics_data: List[Dict], grokking_viz: GrokkingMetricsVisualizer) -> html.Div:
    """
    Create grokking detection visualizations.

    Handles experiments both with and without validation data.
    For experiments without val_loss, shows a friendly message.
    """
    # Check if we have the necessary data for grokking detection
    if not metrics_data or len(metrics_data) < 50:
        return html.Div([
            html.H5("Grokking Detection Metrics", className="mb-3"),
            dbc.Alert([
                html.H5("Insufficient Data", className="alert-heading"),
                html.P("Grokking detection requires at least 50 iterations of training data."),
                html.P(f"Current iterations: {len(metrics_data)}", className="mb-0")
            ], color="info")
        ], className="p-3")

    # Extract data
    has_val_loss = any('val_loss' in m for m in metrics_data)

    if not has_val_loss:
        return html.Div([
            html.H5("Grokking Detection Metrics", className="mb-3"),
            dbc.Alert([
                html.H5("Validation Data Not Available", className="alert-heading"),
                html.P("This experiment does not track validation loss, which is required for grokking detection."),
                html.P("Grokking detection requires:"),
                html.Ul([
                    html.Li("Training loss (train_loss)"),
                    html.Li("Validation loss (val_loss)"),
                    html.Li("Optional: Cross-modal metrics (l3_metrics)")
                ]),
                html.P("To enable grokking detection, modify the training script to log validation metrics.",
                       className="mb-0")
            ], color="warning")
        ], className="p-3")

    # Extract time series data
    iterations = [m['iteration'] for m in metrics_data]
    train_loss = [m.get('train_loss', m.get('loss', 0)) for m in metrics_data]
    val_loss = [m.get('val_loss', 0) for m in metrics_data]

    # Run grokking detection
    criteria = {}
    score = 0

    # Criterion 1: Gap collapse
    gap_detected = detect_gap_collapse(train_loss, val_loss)
    criteria['Gap Collapse'] = gap_detected
    if gap_detected:
        score += 1

    # Criterion 2: Plateau → drop
    plateau_detected, plateaus, drops = detect_plateau_drop(val_loss)
    criteria['Plateau → Drop'] = plateau_detected
    if plateau_detected:
        score += 1

    # Criterion 3: Sustained improvement
    sustained_detected, slope, r_squared, trend_line = detect_sustained_improvement(val_loss)
    criteria['Sustained Improvement'] = sustained_detected
    if sustained_detected:
        score += 1

    # Criterion 4: Cross-modal transfer (if available)
    has_cross_modal = any('l3_metrics' in m for m in metrics_data)
    if has_cross_modal:
        l3_metrics = [m.get('l3_metrics', {}) for m in metrics_data]
        transfer_detected, improvements = detect_cross_modal_transfer(l3_metrics)
        criteria['Cross-Modal Transfer'] = transfer_detected
        if transfer_detected:
            score += 1
    else:
        criteria['Cross-Modal Transfer'] = False

    # Criterion 5: Statistical stability
    stable, current_cv = detect_statistical_stability(val_loss)
    criteria['Statistical Stability'] = stable
    if stable:
        score += 1

    # Build visualization content
    content = html.Div([
        html.H5("Grokking Detection Metrics", className="mb-3"),
        html.P("5-criteria grokking detection system tracks phase transitions from memorization to generalization.",
               className="mb-4"),

        # Grokking score banner
        grokking_viz.create_grokking_score_banner(criteria, score),

        # Criterion cards
        html.Div([
            grokking_viz.create_criterion_card(
                "Gap Collapse",
                criteria['Gap Collapse'],
                val_loss[-1] - train_loss[-1] if len(val_loss) > 0 and len(train_loss) > 0 else None,
                "Val loss - Train loss < 0.05"
            ),
            grokking_viz.create_criterion_card(
                "Plateau → Drop",
                criteria['Plateau → Drop'],
                None,
                f"{len(drops)} drop events detected" if drops else "No sudden drops"
            ),
            grokking_viz.create_criterion_card(
                "Sustained Improvement",
                criteria['Sustained Improvement'],
                slope if sustained_detected else None,
                f"R² = {r_squared:.3f}" if sustained_detected else "No clear trend"
            ),
            grokking_viz.create_criterion_card(
                "Cross-Modal Transfer",
                criteria['Cross-Modal Transfer'],
                None,
                "All modalities improved" if criteria['Cross-Modal Transfer'] else "Not available or not met"
            ),
            grokking_viz.create_criterion_card(
                "Statistical Stability",
                criteria['Statistical Stability'],
                current_cv,
                f"CV = {current_cv:.4f}" if current_cv != float('inf') else "Insufficient data"
            )
        ], style={'display': 'flex', 'flexWrap': 'wrap', 'gap': '10px'}, className="mb-4"),

        # Individual plots
        html.H5("Detailed Metrics", className="mb-3 mt-4"),

        grokking_viz.create_gap_collapse_plot(iterations, train_loss, val_loss),

        grokking_viz.create_plateau_drop_plot(iterations, val_loss, plateaus, drops),

        grokking_viz.create_sustained_improvement_plot(
            iterations, val_loss,
            trend_line if sustained_detected else None,
            slope if sustained_detected else None,
            r_squared if sustained_detected else None
        ),

        grokking_viz.create_stability_plot(iterations, val_loss),

        # Cross-modal plot (if available)
        grokking_viz.create_cross_modal_plot(iterations, l3_metrics) if has_cross_modal else html.Div([
            dbc.Alert("Cross-modal metrics not available for this experiment.", color="info", className="mt-3")
        ])

    ], className="p-3")

    return content


def create_live_monitor_tab(experiment_path: Path, metadata: Dict) -> html.Div:
    """Create the Live Monitor tab content with all visualizations."""

    if metadata['status'] == 'DESIGN_ONLY':
        return dbc.Alert([
            html.H5("No Training Data", className="alert-heading"),
            html.P("This experiment has not started training yet."),
            html.P("Training data will appear here once the experiment begins.")
        ], color="info")

    latest_run = metadata['latest_run']
    if not latest_run:
        return dbc.Alert("No runs found", color="warning")

    # Load metrics
    metrics_file = latest_run / "metrics.jsonl"
    if not metrics_file.exists():
        return dbc.Alert("No metrics file found", color="warning")

    # Parse metrics data
    metrics_data = load_metrics_data(metrics_file)

    # Load config for level names
    config = metadata.get('config', {})
    curriculum = config.get('curriculum', {})
    level_names = {int(k): v.get('name', f'Level {k}') for k, v in curriculum.items()} if curriculum else {}

    # Initialize grokking visualizer
    grokking_viz = GrokkingMetricsVisualizer()

    return html.Div([
        html.H5(f"Run: {latest_run.name}", className="mb-3"),

        # Status indicator
        dbc.Alert([
            html.I(className=f"bi bi-{'play-circle-fill' if metadata['status'] == 'RUNNING' else 'check-circle-fill'} me-2"),
            f"Status: {metadata['status']}"
        ], color="success" if metadata['status'] == 'RUNNING' else "secondary", className="mb-3"),

        # Sub-tabs for different metrics categories
        dbc.Tabs([
            # Training Metrics Tab
            dbc.Tab(
                html.Div([
                    html.H5("Training Loss", className="mt-3 mb-3"),
                    dcc.Graph(
                        figure=create_loss_curve(metrics_data),
                        className="mb-4",
                        config={'staticPlot': True, 'displayModeBar': False}
                    ),

                    html.H5("Convergence & Stability", className="mt-4 mb-3"),
                    dcc.Graph(
                        figure=create_convergence_chart(metrics_data),
                        className="mb-4",
                        config={'staticPlot': True, 'displayModeBar': False},
                        style={'height': '400px', 'width': '100%'}
                    ),

                    html.H5("Gradient Norm", className="mt-4 mb-3"),
                    dcc.Graph(figure=create_gradient_norm_chart(metrics_data), className="mb-4"),

                    html.H5("Learning Rate", className="mt-4 mb-3"),
                    dcc.Graph(figure=create_learning_rate_chart(metrics_data), className="mb-4"),
                ], className="p-3"),
                label="📈 Training Metrics",
                tab_id="training-metrics"
            ),

            # BDH Metrics Tab
            dbc.Tab(
                html.Div([
                    html.H5("BDH-Specific Metrics", className="mt-3 mb-3"),
                    dcc.Graph(figure=create_bdh_metrics_chart(metrics_data), className="mb-4"),

                    html.H5("Layer Activations (Mean Magnitude)", className="mt-4 mb-3"),
                    dcc.Graph(figure=create_layer_activations_chart(metrics_data, n_layers=config.get('model', {}).get('n_layer', 12)), className="mb-4"),

                    html.H5("Active Neurons per Layer (256 Primitives Hypothesis)", className="mt-4 mb-3"),
                    dcc.Graph(figure=create_active_neurons_chart(metrics_data, n_layers=config.get('model', {}).get('n_layer', 12)), className="mb-4"),

                    html.H5("Phase Progression", className="mt-4 mb-3"),
                    dcc.Graph(figure=create_phase_progression_chart(metrics_data), className="mb-4"),

                    html.H5("Curriculum Progression", className="mt-4 mb-3"),
                    dcc.Graph(figure=create_level_progression_chart(metrics_data, level_names), className="mb-4"),
                ], className="p-3"),
                label="🧬 BDH Metrics",
                tab_id="bdh-metrics"
            ),

            # System Resources Tab
            dbc.Tab(
                html.Div([
                    html.H5("GPU Utilization", className="mt-3 mb-3"),
                    dcc.Graph(
                        figure=create_gpu_utilization_chart(metrics_data),
                        className="mb-4",
                        config={'staticPlot': True, 'displayModeBar': False},
                        style={'height': '400px', 'width': '100%'}
                    ),

                    html.H5("GPU Memory", className="mt-4 mb-3"),
                    dcc.Graph(
                        figure=create_gpu_memory_chart(metrics_data),
                        className="mb-4",
                        config={'staticPlot': True, 'displayModeBar': False},
                        style={'height': '400px', 'width': '100%'}
                    ),

                    html.H5("GPU Temperature", className="mt-4 mb-3"),
                    dcc.Graph(
                        figure=create_gpu_temperature_chart(metrics_data),
                        className="mb-4",
                        config={'staticPlot': True, 'displayModeBar': False},
                        style={'height': '400px', 'width': '100%'}
                    ),

                    html.H5("GPU Power", className="mt-4 mb-3"),
                    dcc.Graph(
                        figure=create_gpu_power_chart(metrics_data),
                        className="mb-4",
                        config={'staticPlot': True, 'displayModeBar': False},
                        style={'height': '400px', 'width': '100%'}
                    ),

                    html.H5("CPU & RAM", className="mt-4 mb-3"),
                    dcc.Graph(
                        figure=create_system_resources_chart(metrics_data),
                        className="mb-4",
                        config={'staticPlot': True, 'displayModeBar': False},
                        style={'height': '400px', 'width': '100%'}
                    )
                ], className="p-3"),
                label="💻 System Resources",
                tab_id="system-resources"
            ),

            # Cross-Modal Alignment Tab
            dbc.Tab(
                html.Div([
                    dcc.Graph(figure=create_cross_modal_alignment_chart(metrics_data), className="mb-4")
                ], className="p-3"),
                label="🔄 Cross-Modal",
                tab_id="cross-modal"
            ),

            # Grokking Metrics Tab
            dbc.Tab(
                create_grokking_content(metrics_data, grokking_viz),
                label="🧠 Grokking",
                tab_id="grokking"
            ),
        ], id="metrics-subtabs", active_tab="training-metrics"),

        # Auto-refresh disabled - reload page manually to see updates
        # TODO: Implement proper callback-based refresh to prevent page duplication
        # dcc.Interval(
        #     id='metrics-refresh-interval',
        #     interval=10*1000,  # 10 seconds
        #     n_intervals=0,
        #     disabled=(metadata['status'] != 'RUNNING')
        # ) if metadata['status'] == 'RUNNING' else html.Div()
        html.Div()
    ])


def find_checkpoints(run_path: Path) -> List[Dict]:
    """Find all checkpoint files in the run directory."""
    checkpoints = []
    checkpoints_dir = run_path / "checkpoints"

    if not checkpoints_dir.exists():
        return checkpoints

    for ckpt_file in sorted(checkpoints_dir.glob("*.pt"), reverse=True):
        # Extract iteration from filename if possible
        iteration = None
        if "iter_" in ckpt_file.stem:
            try:
                iteration = int(ckpt_file.stem.split("iter_")[1].split("_")[0])
            except (ValueError, IndexError):
                pass

        checkpoints.append({
            'name': ckpt_file.name,
            'path': ckpt_file,
            'iteration': iteration,
            'size_mb': ckpt_file.stat().st_size / (1024 * 1024)
        })

    return checkpoints


def create_snapshot_analysis_tab(experiment_path: Path, metadata: Dict) -> html.Div:
    """Create the Snapshot Analysis tab content."""

    if metadata['status'] == 'DESIGN_ONLY':
        return dbc.Alert([
            html.H5("No Checkpoints Available", className="alert-heading"),
            html.P("This experiment has not created any checkpoints yet."),
            html.P("Checkpoints will appear here once training begins.")
        ], color="info")

    latest_run = metadata['latest_run']
    if not latest_run:
        return dbc.Alert("No runs found", color="warning")

    # Find all checkpoints
    checkpoints = find_checkpoints(latest_run)

    if not checkpoints:
        return dbc.Alert([
            html.H5("No Checkpoints Found", className="alert-heading"),
            html.P(f"No checkpoint files found in: {latest_run / 'checkpoints'}"),
            html.P("Checkpoints are saved during training with .pt extension")
        ], color="warning")

    # Create checkpoint selector
    checkpoint_options = []
    for ckpt in checkpoints:
        label = ckpt['name']
        if ckpt['iteration']:
            label = f"{ckpt['name']} (Iter {ckpt['iteration']:,}) - {ckpt['size_mb']:.1f}MB"
        else:
            label = f"{ckpt['name']} - {ckpt['size_mb']:.1f}MB"
        checkpoint_options.append({'label': label, 'value': str(ckpt['path'])})

    return html.Div([
        html.H5("Checkpoint Analysis", className="mb-3"),

        # Checkpoint selector
        dbc.Card([
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        html.Label("Select Checkpoint:", className="fw-bold"),
                        dcc.Dropdown(
                            id='checkpoint-selector',
                            options=checkpoint_options,
                            value=checkpoint_options[0]['value'] if checkpoint_options else None,
                            clearable=False,
                            placeholder="Select a checkpoint to analyze..."
                        )
                    ], md=8),
                    dbc.Col([
                        html.Label("\u00A0", className="fw-bold"),  # Empty label for alignment
                        dbc.Button(
                            [html.I(className="bi bi-arrow-clockwise me-2"), "Load & Analyze"],
                            id="load-checkpoint-btn",
                            color="primary",
                            className="w-100"
                        )
                    ], md=4)
                ]),
                html.Div(id="checkpoint-info", className="mt-3")
            ])
        ], className="mb-4"),

        # Analysis results
        html.Div(id="snapshot-analysis-content", children=[
            dbc.Alert([
                html.I(className="bi bi-info-circle me-2"),
                "Select a checkpoint and click 'Load & Analyze' to see detailed visualizations"
            ], color="info")
        ])
    ])


def create_model_card_tab(experiment_path: Path, metadata: Dict) -> html.Div:
    """Create the Model Card tab content."""

    config = metadata.get('config')

    if not config:
        return dbc.Alert([
            html.H5("No Model Configuration", className="alert-heading"),
            html.P("Model configuration will be available after training starts.")
        ], color="info")

    # Extract model info
    model_info = config.get('model', {})
    n_layer = model_info.get('n_layer', 'N/A')
    n_embd = model_info.get('n_embd', 'N/A')
    n_head = model_info.get('n_head', 'N/A')
    vocab_size = model_info.get('vocab_size', 'N/A')

    # Calculate parameters
    total_params = "N/A"
    if all(isinstance(x, int) for x in [n_layer, n_embd, n_head]):
        # Simplified calculation
        mlp_mult = model_info.get('mlp_internal_dim_multiplier', 128)
        params_per_layer = (n_embd * n_embd * 4) + (n_embd * mlp_mult * n_embd)
        total_params = f"{(params_per_layer * n_layer / 1e6):.1f}M"

    return html.Div([
        dbc.Row([
            # Architecture
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader(html.H6("Architecture", className="mb-0")),
                    dbc.CardBody([
                        html.Dl([
                            html.Dt("Layers"), html.Dd(str(n_layer)),
                            html.Dt("Embedding Dim"), html.Dd(str(n_embd)),
                            html.Dt("Attention Heads"), html.Dd(str(n_head)),
                            html.Dt("Vocabulary Size"), html.Dd(str(vocab_size)),
                            html.Dt("Total Parameters"), html.Dd(total_params),
                        ])
                    ])
                ])
            ], md=6),

            # Training Config
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader(html.H6("Training Configuration", className="mb-0")),
                    dbc.CardBody([
                        html.Dl([
                            html.Dt("Max Iterations"), html.Dd(str(config.get('max_iters', 'N/A'))),
                            html.Dt("Batch Size"), html.Dd(str(config.get('batch_size', 'N/A'))),
                            html.Dt("Learning Rate"), html.Dd(str(config.get('learning_rate', 'N/A'))),
                            html.Dt("Device"), html.Dd(str(config.get('device', 'N/A'))),
                        ])
                    ])
                ])
            ], md=6)
        ], className="mb-3"),

        # Datasets
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader(html.H6("Datasets", className="mb-0")),
                    dbc.CardBody([
                        html.P("Dataset information will be extracted from config.json"),
                        html.Small("(Coming soon: detailed dataset composition)", className="text-muted")
                    ])
                ])
            ])
        ], className="mb-3"),

        # Checkpoints
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardHeader(html.H6("Checkpoints", className="mb-0")),
                    dbc.CardBody([
                        html.P(f"Run: {metadata['latest_run'].name if metadata['latest_run'] else 'N/A'}"),
                        html.P("Checkpoint list: (Coming soon)", className="text-muted")
                    ])
                ])
            ])
        ])
    ])


def layout(experiment_name: str = None, **kwargs):
    """Generate experiment detail page layout."""

    if not experiment_name:
        return dbc.Alert("No experiment specified", color="danger")

    experiment_path = EXPERIMENTS_DIR / experiment_name

    if not experiment_path.exists():
        return dbc.Alert(f"Experiment not found: {experiment_name}", color="danger")

    metadata = get_experiment_metadata(experiment_path)

    return html.Div([
        # Header
        dbc.Row([
            dbc.Col([
                html.H3([
                    html.A(
                        html.I(className="bi bi-arrow-left me-2"),
                        href="/",
                        style={'textDecoration': 'none', 'color': 'inherit'}
                    ),
                    experiment_name
                ], className="mb-2"),
            ], md=8),
            dbc.Col([
                dbc.Badge(
                    metadata['status'],
                    color="success" if metadata['status'] == 'RUNNING' else
                          "secondary" if metadata['status'] == 'COMPLETED' else
                          "info",
                    className="float-end"
                )
            ], md=4, className="text-end")
        ], className="mb-4"),

        # Tabs
        dbc.Tabs([
            dbc.Tab(
                create_documentation_tab(experiment_path),
                label="📄 Documentation",
                tab_id="documentation",
                className="p-3"
            ),
            dbc.Tab(
                create_live_monitor_tab(experiment_path, metadata),
                label="📊 Live Monitor",
                tab_id="live-monitor",
                className="p-3"
            ),
            dbc.Tab(
                create_3d_viewer_content(experiment_path, metadata),
                label="🧠 3D Neuron Viewer",
                tab_id="3d-viewer",
                className="p-3"
            ),
            dbc.Tab(
                create_snapshot_analysis_tab(experiment_path, metadata),
                label="🔬 Snapshot Analysis",
                tab_id="snapshot-analysis",
                className="p-3"
            ),
            dbc.Tab(
                create_inference_tab(
                    experiment_path,
                    metadata['latest_run'].name if metadata['latest_run'] else '',
                    metadata['config'] or {}
                ) if metadata['latest_run'] and metadata['config'] else dbc.Alert(
                    "Inference tab requires a trained checkpoint. Start training to enable this feature.",
                    color="info"
                ),
                label="💬 Inference",
                tab_id="inference",
                className="p-3"
            ),
            dbc.Tab(
                create_model_card_tab(experiment_path, metadata),
                label="🏷️ Model Card",
                tab_id="model-card",
                className="p-3"
            ),
        ], id="experiment-tabs", active_tab="documentation")
    ])


# ============================================================================
# Callbacks
# ============================================================================

@callback(
    Output('snapshot-analysis-content', 'children'),
    Output('checkpoint-info', 'children'),
    Input('load-checkpoint-btn', 'n_clicks'),
    State('checkpoint-selector', 'value'),
    prevent_initial_call=True
)
def load_and_analyze_checkpoint(n_clicks, checkpoint_path_str):
    """
    Callback to load and analyze selected checkpoint.

    Triggered when user clicks "Load & Analyze" button.
    """
    if not checkpoint_path_str:
        return [
            dbc.Alert("No checkpoint selected", color="warning")
        ], html.Div()

    checkpoint_path = Path(checkpoint_path_str)

    if not checkpoint_path.exists():
        return [
            dbc.Alert(f"Checkpoint file not found: {checkpoint_path}", color="danger")
        ], html.Div()

    # Analyze checkpoint using optimized analyzer
    analyzer = CheckpointAnalyzer()
    analysis = analyzer.analyze_checkpoint(checkpoint_path)

    # Check for errors
    if 'error' in analysis:
        return [
            dbc.Alert([
                html.H5("Analysis Failed", className="alert-heading"),
                html.P(analysis['error'])
            ], color="danger")
        ], html.Div()

    # Extract results
    arch_viz = analysis['architecture_3d']
    checkpoint_info = analysis['checkpoint_info']
    model_config = analysis['model_config']

    # Create checkpoint info display
    info_display = dbc.Card([
        dbc.CardBody([
            html.H5("Checkpoint Information", className="mb-3"),
            dbc.Row([
                dbc.Col([
                    html.Strong("Iteration:"),
                    html.P(f"{checkpoint_info.get('iteration', 'Unknown')}")
                ], md=3),
                dbc.Col([
                    html.Strong("Epoch:"),
                    html.P(f"{checkpoint_info.get('epoch', 'Unknown')}")
                ], md=3),
                dbc.Col([
                    html.Strong("Train Loss:"),
                    html.P(f"{checkpoint_info.get('train_loss', 'N/A')}")
                ], md=3),
                dbc.Col([
                    html.Strong("Val Loss:"),
                    html.P(f"{checkpoint_info.get('best_val_loss', 'N/A')}")
                ], md=3),
            ]),
            html.Hr(),
            html.H6("Model Configuration"),
            dbc.Row([
                dbc.Col([
                    html.Small("Layers: "),
                    html.Strong(f"{model_config['n_layer']}")
                ], md=2),
                dbc.Col([
                    html.Small("Embedding: "),
                    html.Strong(f"{model_config['n_embd']}")
                ], md=2),
                dbc.Col([
                    html.Small("Heads: "),
                    html.Strong(f"{model_config['n_head']}")
                ], md=2),
                dbc.Col([
                    html.Small("Vocab: "),
                    html.Strong(f"{model_config['vocab_size']}")
                ], md=3),
                dbc.Col([
                    html.Small("Block Size: "),
                    html.Strong(f"{model_config['block_size']}")
                ], md=3),
            ])
        ])
    ], className="mb-3", color="light")

    # Create visualization content
    viz_content = html.Div([
        dbc.Alert([
            html.I(className="bi bi-check-circle me-2"),
            "Checkpoint loaded successfully! Visualizations below."
        ], color="success"),

        # 3D Architecture Visualization
        dbc.Card([
            dbc.CardHeader(html.H5("🏗️ 3D Model Architecture")),
            dbc.CardBody([
                dcc.Graph(
                    figure=arch_viz,
                    config={'displayModeBar': True, 'displaylogo': False},
                    style={'height': '800px'}
                )
            ])
        ], className="mb-4"),

        # Grokking Metrics
        dbc.Card([
            dbc.CardHeader(html.H5("📊 Grokking Metrics")),
            dbc.CardBody([
                dcc.Graph(
                    figure=analysis.get('grokking_metrics', go.Figure()),
                    config={'displayModeBar': True, 'displaylogo': False},
                    style={'height': '500px'}
                )
            ])
        ], className="mb-4"),

        # Layer Activations
        dbc.Card([
            dbc.CardHeader(html.H5("🔥 Layer Activations")),
            dbc.CardBody([
                dcc.Graph(
                    figure=analysis.get('layer_activations', go.Figure()),
                    config={'displayModeBar': True, 'displaylogo': False},
                    style={'height': '500px'}
                )
            ])
        ], className="mb-4"),

        # Attention Flow
        dbc.Card([
            dbc.CardHeader(html.H5("🧠 Attention Flow")),
            dbc.CardBody([
                dcc.Graph(
                    figure=analysis.get('attention_flow', go.Figure()),
                    config={'displayModeBar': True, 'displaylogo': False},
                    style={'height': '500px'}
                )
            ])
        ], className="mb-4"),

        # Neuron Details
        dbc.Card([
            dbc.CardHeader(html.H5("🎯 Neuron Details")),
            dbc.CardBody([
                dcc.Graph(
                    figure=analysis.get('neuron_details', go.Figure()),
                    config={'displayModeBar': True, 'displaylogo': False},
                    style={'height': '600px'}
                )
            ])
        ])
    ])

    return viz_content, info_display


@callback(
    Output('3d-viz-content', 'children'),
    Output('3d-layer-selector', 'max'),
    Output('3d-layer-selector', 'marks'),
    Input('3d-update-btn', 'n_clicks'),
    State('3d-text-input', 'value'),
    State('3d-layer-selector', 'value'),
    State('3d-checkpoint-path', 'children'),
    prevent_initial_call=True
)
def update_3d_visualization(n_clicks, input_text, selected_layer, checkpoint_path_str):
    """
    Callback to update 3D neuron visualization based on user input.

    Triggered when user clicks "Update Visualization" button.
    """
    if not checkpoint_path_str or not input_text:
        return [
            dbc.Alert("Please enter text and ensure checkpoint is loaded", color="warning")
        ], 5, {i: f'L{i}' for i in range(6)}

    checkpoint_path = Path(checkpoint_path_str)

    if not checkpoint_path.exists():
        return [
            dbc.Alert(f"Checkpoint not found: {checkpoint_path}", color="danger")
        ], 5, {i: f'L{i}' for i in range(6)}

    # Load model and capture activations
    viewer = Live3DViewer(checkpoint_path)

    if not viewer.model:
        return [
            dbc.Alert("Error loading model from checkpoint", color="danger")
        ], 5, {i: f'L{i}' for i in range(6)}

    # Capture activations for input text
    layer_activations = viewer.capture_activations(input_text)

    if not layer_activations:
        return [
            dbc.Alert("No activation data captured", color="warning")
        ], 5, {i: f'L{i}' for i in range(6)}

    # Get number of layers
    n_layers = len(layer_activations)
    layer_marks = {i: f'L{i}' for i in range(n_layers)}

    # Clamp selected layer to valid range
    selected_layer = min(max(0, selected_layer), n_layers - 1)

    # Create visualizations
    viz_content = []

    # Add info banner
    viz_content.append(
        dbc.Alert([
            html.Strong("Input: "),
            html.Code(input_text[:100] + ("..." if len(input_text) > 100 else ""), className="text-white"),
            html.Br(),
            html.Small(f"Viewing Layer {selected_layer} of {n_layers} layers")
        ], color="info", className="mb-3")
    )

    # 3D neuron visualization (main visualization)
    viz_content.append(
        dbc.Card([
            dbc.CardHeader(html.H5(f"🧠 Layer {selected_layer} Neuron Activations (3D)", className="mb-0")),
            dbc.CardBody([
                dcc.Graph(
                    figure=viewer.create_3d_neuron_viz(layer_activations, layer=selected_layer),
                    config={'displayModeBar': True, 'displaylogo': False},
                    style={'height': '600px'}
                )
            ])
        ], className="mb-4")
    )

    # Layer comparison heatmap
    viz_content.append(
        dbc.Card([
            dbc.CardHeader(html.H5("📊 All Layers Comparison", className="mb-0")),
            dbc.CardBody([
                dcc.Graph(
                    figure=viewer.create_layer_comparison_heatmap(layer_activations),
                    config={'displayModeBar': True, 'displaylogo': False},
                    style={'height': '400px'}
                )
            ])
        ], className="mb-4")
    )

    # Layer 0 spotlight (if viewing Layer 0)
    if selected_layer == 0:
        l0_data = layer_activations.get('L0', {})
        viz_content.append(
            dbc.Alert([
                html.H5("⚡ Layer 0 Spotlight", className="alert-heading mb-3"),
                html.Div([
                    dbc.Row([
                        dbc.Col([
                            html.Strong("Mean Activation:"),
                            html.P(f"{l0_data.get('mean', 0):.4f}", className="mb-0 text-primary fs-4")
                        ], md=3),
                        dbc.Col([
                            html.Strong("Max Activation:"),
                            html.P(f"{l0_data.get('max', 0):.4f}", className="mb-0 text-success fs-4")
                        ], md=3),
                        dbc.Col([
                            html.Strong("Sparsity:"),
                            html.P(f"{l0_data.get('sparsity', 0):.1f}%", className="mb-0 text-warning fs-4")
                        ], md=3),
                        dbc.Col([
                            html.Strong("Active Neurons:"),
                            html.P(f"{len([x for x in l0_data.get('activations', []) if x > 0.01])}",
                                   className="mb-0 text-info fs-4")
                        ], md=3),
                    ])
                ]),
                html.Hr(),
                html.P([
                    "This is Layer 0 with the 256-neuron constraint. ",
                    html.Strong("Strategy: " + str(viewer.config.get('layer0_strategy', 'unknown')).upper()),
                    " - Critical for understanding primitive formation."
                ], className="mb-0 small")
            ], color="primary", className="mb-4")
        )

    return viz_content, n_layers - 1, layer_marks
