"""
Experiment Detail Page

View training metrics and model details for a specific experiment.

BDH-Specific Metrics:
- Loss & Accuracy (standard)
- Encoder/Decoder Norms (Hebbian synaptic strength)
- Gradient Norm (training dynamics)
- GPU Utilization (system resources)
"""

import dash
from dash import html, dcc, callback, Input, Output, State
import dash_bootstrap_components as dbc
from pathlib import Path
import json
import sys
import torch
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Add BDH root to path for model imports
BDH_ROOT = Path(__file__).parent.parent.parent.parent.parent
EXPERIMENTS_DIR = BDH_ROOT / "experiments"
sys.path.insert(0, str(BDH_ROOT))

# Import inference component
sys.path.insert(0, str(Path(__file__).parent.parent))
from components.inference import create_inference_interface

try:
    from bdh import BDH, BDHConfig
    BDH_AVAILABLE = True
except ImportError:
    BDH_AVAILABLE = False

dash.register_page(__name__, path='/experiment')


def load_metrics(run_path):
    """Load metrics from JSONL file"""
    metrics_file = Path(run_path) / "metrics.jsonl"
    if not metrics_file.exists():
        return []

    metrics = []
    with open(metrics_file) as f:
        for line in f:
            try:
                metrics.append(json.loads(line))
            except:
                continue

    return metrics


def load_config(run_path):
    """Load experiment config"""
    config_file = Path(run_path) / "config.json"
    if not config_file.exists():
        return {}

    try:
        with open(config_file) as f:
            return json.load(f)
    except:
        return {}


def load_readme(exp_path):
    """Load experiment README"""
    readme_file = Path(exp_path) / "README.md"
    if not readme_file.exists():
        return "No README.md found"

    try:
        return readme_file.read_text()
    except:
        return "Error loading README.md"


def create_loss_chart(metrics):
    """Training and validation loss curves"""
    if not metrics:
        return go.Figure()

    iterations = [m['iteration'] for m in metrics]
    train_loss = [m.get('train_loss', 0) for m in metrics]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=iterations,
        y=train_loss,
        mode='lines',
        name='Training Loss',
        line=dict(color='#3498db', width=2)
    ))

    fig.update_layout(
        title="Training Loss",
        xaxis_title="Iteration",
        yaxis_title="Loss",
        template="plotly_white",
        hovermode='x unified'
    )

    return fig


def create_accuracy_chart(metrics):
    """Training accuracy over time"""
    if not metrics:
        return go.Figure()

    iterations = [m['iteration'] for m in metrics]
    accuracy = [m.get('train_accuracy', 0) for m in metrics]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=iterations,
        y=accuracy,
        mode='lines',
        name='Training Accuracy',
        line=dict(color='#2ecc71', width=2),
        fill='tozeroy',
        fillcolor='rgba(46, 204, 113, 0.1)'
    ))

    fig.update_layout(
        title="Training Accuracy",
        xaxis_title="Iteration",
        yaxis_title="Accuracy (%)",
        template="plotly_white",
        hovermode='x unified'
    )

    return fig


def create_hebbian_chart(metrics):
    """
    Hebbian Learning Metrics

    Encoder/Decoder norms show synaptic strength evolution.
    In BDH, these parameters are shared across ALL iterations.
    """
    if not metrics:
        return go.Figure()

    iterations = [m['iteration'] for m in metrics]
    encoder_norm = [m.get('encoder_norm', 0) for m in metrics]
    decoder_norm = [m.get('decoder_norm', 0) for m in metrics]
    encoder_v_norm = [m.get('encoder_v_norm', 0) for m in metrics]

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=iterations,
        y=encoder_norm,
        mode='lines',
        name='Encoder Norm',
        line=dict(color='#e74c3c', width=2)
    ))

    fig.add_trace(go.Scatter(
        x=iterations,
        y=decoder_norm,
        mode='lines',
        name='Decoder Norm',
        line=dict(color='#9b59b6', width=2)
    ))

    fig.add_trace(go.Scatter(
        x=iterations,
        y=encoder_v_norm,
        mode='lines',
        name='Encoder V Norm',
        line=dict(color='#3498db', width=2)
    ))

    fig.update_layout(
        title="Hebbian Learning: Encoder/Decoder/Encoder-V Norms (Shared Parameters)",
        xaxis_title="Iteration",
        yaxis_title="Parameter Norm",
        template="plotly_white",
        hovermode='x unified',
        annotations=[dict(
            text="Higher norms = stronger synaptic connections. Saturation (<1% growth) indicates convergence.",
            xref="paper", yref="paper",
            x=0.5, y=1.05,
            showarrow=False,
            font=dict(size=10, color='gray')
        )]
    )

    return fig


def create_gradient_chart(metrics):
    """Gradient norm tracking"""
    if not metrics:
        return go.Figure()

    iterations = [m['iteration'] for m in metrics]
    # Try both 'grad_norm' (v3) and 'gradient_norm' (other experiments)
    grad_norm = [m.get('grad_norm', m.get('gradient_norm', 0)) for m in metrics]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=iterations,
        y=grad_norm,
        mode='lines',
        name='Gradient Norm',
        line=dict(color='#f39c12', width=2)
    ))

    fig.update_layout(
        title="Gradient Norm (Training Stability)",
        xaxis_title="Iteration",
        yaxis_title="Gradient Norm",
        template="plotly_white",
        hovermode='x unified'
    )

    return fig


def create_system_chart(metrics, config=None):
    """GPU and system metrics"""
    if not metrics:
        return go.Figure()

    iterations = [m['iteration'] for m in metrics]

    # Determine which GPU is being used from config
    gpu_id = None
    if config and 'device' in config:
        device_str = config['device']
        if 'cuda:0' in device_str:
            gpu_id = 0
        elif 'cuda:1' in device_str:
            gpu_id = 1

    # Collect GPU metrics from the correct GPU
    gpu_util = []
    gpu_mem = []
    gpu_temp = []

    for m in metrics:
        # If we know which GPU, use those specific metrics
        if gpu_id is not None:
            util = m.get(f'gpu{gpu_id}_util', None)
            mem = m.get(f'gpu{gpu_id}_mem_used', None)
            temp = m.get(f'gpu{gpu_id}_temp', None)
        else:
            # Fallback: try gpu0, gpu1, or generic gpu keys
            util = m.get('gpu0_util', m.get('gpu1_util', m.get('gpu_util', None)))
            mem = m.get('gpu0_mem_used', m.get('gpu1_mem_used', m.get('gpu_mem_used', None)))
            temp = m.get('gpu0_temp', m.get('gpu1_temp', m.get('gpu_temp', None)))

        if util is not None:
            gpu_util.append(util)
        if mem is not None:
            gpu_mem.append(mem)
        if temp is not None:
            gpu_temp.append(temp)

    if not gpu_util and not gpu_mem and not gpu_temp:
        return go.Figure().add_annotation(
            text="No GPU metrics available",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False
        )

    fig = make_subplots(
        rows=3, cols=1,
        subplot_titles=("GPU Utilization %", "GPU Memory (MB)", "GPU Temperature (°C)"),
        vertical_spacing=0.12
    )

    if gpu_util:
        fig.add_trace(go.Scatter(
            x=iterations[:len(gpu_util)],
            y=gpu_util,
            mode='lines',
            name='GPU Util %',
            line=dict(color='#16a085', width=2)
        ), row=1, col=1)

    if gpu_mem:
        fig.add_trace(go.Scatter(
            x=iterations[:len(gpu_mem)],
            y=gpu_mem,
            mode='lines',
            name='GPU Memory (MB)',
            line=dict(color='#c0392b', width=2)
        ), row=2, col=1)

    if gpu_temp:
        fig.add_trace(go.Scatter(
            x=iterations[:len(gpu_temp)],
            y=gpu_temp,
            mode='lines',
            name='GPU Temp (°C)',
            line=dict(color='#e67e22', width=2)
        ), row=3, col=1)

    # Add GPU ID to title if known
    title = "System Resources"
    if gpu_id is not None:
        title = f"System Resources (GPU {gpu_id})"

    fig.update_layout(
        title=title,
        template="plotly_white",
        hovermode='x unified',
        height=800
    )

    fig.update_xaxes(title_text="Iteration", row=3, col=1)
    fig.update_yaxes(title_text="%", range=[0, 100], row=1, col=1)  # GPU utilization 0-100%
    fig.update_yaxes(title_text="MB", row=2, col=1)
    fig.update_yaxes(title_text="°C", row=3, col=1)

    return fig


def create_comparison_loss_chart(metrics1, metrics2, name1, name2):
    """Overlay loss curves for two experiments"""
    fig = go.Figure()

    if metrics1:
        iterations1 = [m['iteration'] for m in metrics1]
        loss1 = [m.get('train_loss', 0) for m in metrics1]

        fig.add_trace(go.Scatter(
            x=iterations1,
            y=loss1,
            mode='lines',
            name=name1,
            line=dict(color='#3498db', width=2),
            opacity=0.8
        ))

    if metrics2:
        iterations2 = [m['iteration'] for m in metrics2]
        loss2 = [m.get('train_loss', 0) for m in metrics2]

        fig.add_trace(go.Scatter(
            x=iterations2,
            y=loss2,
            mode='lines',
            name=name2,
            line=dict(color='#e74c3c', width=2),
            opacity=0.8
        ))

    # Add 30K iteration marker
    fig.add_vline(x=30000, line_dash="dash", line_color="gray",
                  annotation_text="LR Decay Start (v2)", annotation_position="top")

    fig.update_layout(
        title="Loss Comparison",
        xaxis_title="Iteration",
        yaxis_title="Loss",
        template="plotly_white",
        hovermode='x unified',
        height=400
    )

    return fig


def create_comparison_accuracy_chart(metrics1, metrics2, name1, name2):
    """Overlay accuracy curves for two experiments"""
    fig = go.Figure()

    if metrics1:
        iterations1 = [m['iteration'] for m in metrics1]
        acc1 = [m.get('train_accuracy', 0) for m in metrics1]

        fig.add_trace(go.Scatter(
            x=iterations1,
            y=acc1,
            mode='lines',
            name=name1,
            line=dict(color='#3498db', width=2),
            opacity=0.8
        ))

    if metrics2:
        iterations2 = [m['iteration'] for m in metrics2]
        acc2 = [m.get('train_accuracy', 0) for m in metrics2]

        fig.add_trace(go.Scatter(
            x=iterations2,
            y=acc2,
            mode='lines',
            name=name2,
            line=dict(color='#e74c3c', width=2),
            opacity=0.8
        ))

    # Add 30K iteration marker
    fig.add_vline(x=30000, line_dash="dash", line_color="gray",
                  annotation_text="LR Decay Start (v2)", annotation_position="top")

    fig.update_layout(
        title="Accuracy Comparison",
        xaxis_title="Iteration",
        yaxis_title="Accuracy (%)",
        template="plotly_white",
        hovermode='x unified',
        height=400
    )

    return fig


# Layout
layout = html.Div([
    dcc.Location(id='url', refresh=False),

    dbc.Row([
        dbc.Col([
            html.Div(id='experiment-header'),
            html.Hr()
        ])
    ]),

    dbc.Row([
        dbc.Col([
            dbc.Tabs([
                dbc.Tab(label="Training Metrics", tab_id="metrics"),
                dbc.Tab(label="Compare", tab_id="compare"),
                dbc.Tab(label="Inference", tab_id="inference"),
                dbc.Tab(label="README", tab_id="readme"),
                dbc.Tab(label="Config", tab_id="config"),
            ], id="tabs", active_tab="metrics"),
            html.Div(id='tab-content', className="mt-3")
        ])
    ]),

    # Auto-refresh metrics every 10 seconds
    dcc.Interval(id='metrics-refresh', interval=10000, n_intervals=0),

    # Persistent model state store (survives tab switches)
    dcc.Store(id='inf-model-store', storage_type='session')
])


@callback(
    Output('experiment-header', 'children'),
    Input('url', 'search')
)
def update_header(search):
    """Update experiment header"""
    if not search or '?path=' not in search:
        return dbc.Alert("No experiment selected", color="warning")

    exp_path = search.split('?path=')[1]
    exp_name = Path(exp_path).name

    # Get latest run
    runs_dir = Path(exp_path) / "runs"
    if not runs_dir.exists():
        return dbc.Alert("No runs found", color="warning")

    runs = sorted([r for r in runs_dir.iterdir() if r.is_dir()], key=lambda r: r.stat().st_mtime, reverse=True)
    if not runs:
        return dbc.Alert("No runs found", color="warning")

    latest_run = runs[0]
    config = load_config(latest_run)

    # Model info
    model_info = "Unknown"
    if 'model' in config:
        m = config['model']
        n_layer = m.get('n_layer', '?')
        n_embd = m.get('n_embd', '?')
        n_head = m.get('n_head', '?')
        model_info = f"{n_layer} iterations × {n_embd}D × {n_head} heads"

    return html.Div([
        html.H2([
            html.I(className="bi bi-folder me-3"),
            exp_name
        ]),
        html.P([
            html.Span(model_info, className="badge bg-primary me-2"),
            html.Span(f"Run: {latest_run.name}", className="badge bg-secondary me-2"),
        ]),
        dbc.Button([
            html.I(className="bi bi-arrow-left me-2"),
            "Back to Gallery"
        ], href="/", color="light", size="sm", outline=True)
    ])


@callback(
    Output('tab-content', 'children'),
    Input('tabs', 'active_tab'),
    Input('metrics-refresh', 'n_intervals'),
    State('url', 'search')
)
def update_tab(active_tab, n, search):
    """Update tab content"""
    from dash import ctx

    # Only refresh metrics tab, never refresh inference tab
    if ctx.triggered_id == 'metrics-refresh' and active_tab != 'metrics':
        from dash import no_update
        return no_update

    if not search or '?path=' not in search:
        return dbc.Alert("No experiment selected", color="warning")

    exp_path = search.split('?path=')[1]

    # Get latest run
    runs_dir = Path(exp_path) / "runs"
    if not runs_dir.exists():
        return dbc.Alert("No runs found", color="warning")

    runs = sorted([r for r in runs_dir.iterdir() if r.is_dir()], key=lambda r: r.stat().st_mtime, reverse=True)
    if not runs:
        return dbc.Alert("No runs found", color="warning")

    latest_run = runs[0]

    if active_tab == "metrics":
        metrics = load_metrics(latest_run)

        if not metrics:
            return dbc.Alert("No metrics found. Training may not have started yet.", color="info")

        latest = metrics[-1]
        config = load_config(latest_run)

        # Calculate progress metrics
        current_iter = latest['iteration']
        max_iters = config.get('max_iters', 58593)
        progress_pct = (current_iter / max_iters) * 100
        remaining_iters = max_iters - current_iter

        # Calculate elapsed time from timestamps
        first_timestamp = metrics[0].get('timestamp', 0)
        last_timestamp = latest.get('timestamp', 0)
        elapsed_sec = last_timestamp - first_timestamp
        hours_elapsed = elapsed_sec / 3600

        # Estimate time remaining based on average iteration time
        if current_iter > 0 and elapsed_sec > 0:
            avg_iter_time_sec = elapsed_sec / current_iter
            time_remaining_sec = remaining_iters * avg_iter_time_sec
        else:
            # Fallback to reported iter_time_ms
            iter_time_ms = latest.get('iter_time_ms', 800)
            time_remaining_sec = (remaining_iters * iter_time_ms) / 1000
        hours_remaining = time_remaining_sec / 3600

        # Recent trend analysis (last 10 metrics)
        recent_metrics = metrics[-10:] if len(metrics) >= 10 else metrics
        recent_losses = [m.get('train_loss', 0) for m in recent_metrics]
        recent_accs = [m.get('train_accuracy', 0) for m in recent_metrics]

        # Volatility indicators
        loss_volatility = max(recent_losses) - min(recent_losses) if recent_losses else 0
        acc_volatility = max(recent_accs) - min(recent_accs) if recent_accs else 0
        loss_trend = "↗" if len(recent_losses) >= 2 and recent_losses[-1] > recent_losses[0] else "↘"
        acc_trend = "↗" if len(recent_accs) >= 2 and recent_accs[-1] > recent_accs[0] else "↘"

        # Stability assessment
        if loss_volatility > 0.5:
            stability_color = "danger"
            stability_text = "High Volatility"
            stability_icon = "bi-exclamation-triangle-fill"
        elif loss_volatility > 0.2:
            stability_color = "warning"
            stability_text = "Moderate Volatility"
            stability_icon = "bi-exclamation-circle"
        else:
            stability_color = "success"
            stability_text = "Stable"
            stability_icon = "bi-check-circle-fill"

        return html.Div([
            # Progress Bar
            dbc.Card([
                dbc.CardBody([
                    html.Div([
                        html.H6([
                            html.I(className="bi bi-clock-history me-2"),
                            "Training Progress"
                        ], className="mb-2"),
                        dbc.Progress(
                            value=progress_pct,
                            label=f"{progress_pct:.1f}%",
                            color="primary",
                            className="mb-2",
                            style={"height": "25px"}
                        ),
                        dbc.Row([
                            dbc.Col([
                                html.Small([
                                    html.Strong("Current: "),
                                    f"{current_iter:,}/{max_iters:,} iterations"
                                ])
                            ], md=4),
                            dbc.Col([
                                html.Small([
                                    html.Strong("Elapsed: "),
                                    f"{hours_elapsed:.1f}h"
                                ])
                            ], md=4),
                            dbc.Col([
                                html.Small([
                                    html.Strong("Remaining: "),
                                    f"~{hours_remaining:.1f}h ({remaining_iters:,} iterations)"
                                ])
                            ], md=4),
                        ])
                    ])
                ])
            ], className="mb-3"),

            # Summary stats with trend indicators
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H6("Loss", className="text-muted mb-1"),
                            html.Div([
                                html.H3(f"{latest.get('train_loss', 0):.4f}", className="d-inline me-2"),
                                html.Span(loss_trend, className="fs-4")
                            ])
                        ])
                    ])
                ], md=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H6("Accuracy", className="text-muted mb-1"),
                            html.Div([
                                html.H3(f"{latest.get('train_accuracy', 0):.2f}%", className="d-inline me-2"),
                                html.Span(acc_trend, className="fs-4")
                            ])
                        ])
                    ])
                ], md=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H6("Stability (Last 10)", className="text-muted mb-1"),
                            html.Div([
                                html.I(className=f"bi {stability_icon} me-2"),
                                html.Span(stability_text, className=f"text-{stability_color}")
                            ]),
                            html.Small(f"Loss range: {loss_volatility:.3f}", className="text-muted")
                        ])
                    ])
                ], md=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H6("Gradient Norm", className="text-muted mb-1"),
                            html.H3(f"{latest.get('gradient_norm', 0):.3f}")
                        ])
                    ])
                ], md=3),
            ], className="mb-4"),

            # Recent Trend Table
            dbc.Card([
                dbc.CardHeader([
                    html.I(className="bi bi-graph-up me-2"),
                    "Recent Trend (Last 10 Iterations)"
                ]),
                dbc.CardBody([
                    dbc.Table([
                        html.Thead([
                            html.Tr([
                                html.Th("Iteration"),
                                html.Th("Loss"),
                                html.Th("Accuracy"),
                                html.Th("Perplexity"),
                                html.Th("LR") if recent_metrics and 'learning_rate' in recent_metrics[0] else None
                            ])
                        ]),
                        html.Tbody([
                            html.Tr([
                                html.Td(f"{m['iteration']:,}"),
                                html.Td(f"{m.get('train_loss', 0):.4f}"),
                                html.Td(f"{m.get('train_accuracy', 0):.1f}%"),
                                html.Td(f"{m.get('perplexity', 0):.2f}"),
                                html.Td(f"{m.get('learning_rate', 0):.2e}") if 'learning_rate' in m else None
                            ]) for m in reversed(recent_metrics)
                        ])
                    ], bordered=True, hover=True, size="sm", className="mb-0")
                ])
            ], className="mb-4"),

            # Charts
            dbc.Row([
                dbc.Col([dcc.Graph(figure=create_loss_chart(metrics))], md=6),
                dbc.Col([dcc.Graph(figure=create_accuracy_chart(metrics))], md=6),
            ]),
            dbc.Row([
                dbc.Col([dcc.Graph(figure=create_hebbian_chart(metrics))], md=6),
                dbc.Col([dcc.Graph(figure=create_gradient_chart(metrics))], md=6),
            ]),
            dbc.Row([
                dbc.Col([dcc.Graph(figure=create_system_chart(metrics, config))], md=12),
            ])
        ])

    elif active_tab == "readme":
        readme_content = load_readme(exp_path)
        return dbc.Card([
            dbc.CardBody([
                dcc.Markdown(readme_content, className="markdown-content")
            ])
        ])

    elif active_tab == "inference":
        # Inference tab - use full working interface
        config = load_config(latest_run)
        return create_inference_interface(latest_run, config)

    elif active_tab == "config":
        config = load_config(latest_run)
        return dbc.Card([
            dbc.CardBody([
                html.Pre(json.dumps(config, indent=2), className="bg-light p-3")
            ])
        ])

    elif active_tab == "compare":
        # Compare tab - find related experiments for comparison
        current_exp_name = Path(exp_path).name

        # Find companion experiments (e.g., v1 vs v2)
        related_experiments = []

        # Check for v1/v2 variants
        if current_exp_name.endswith('_v2'):
            base_name = current_exp_name[:-3]  # Remove _v2
            v1_path = EXPERIMENTS_DIR / base_name
            if v1_path.exists():
                related_experiments.append(('v1', base_name, v1_path))
        elif not current_exp_name.endswith('_v2'):
            # This might be v1, check for v2
            v2_path = EXPERIMENTS_DIR / f"{current_exp_name}_v2"
            if v2_path.exists():
                related_experiments.append(('v2', f"{current_exp_name}_v2", v2_path))

        if not related_experiments:
            return dbc.Alert([
                html.I(className="bi bi-info-circle me-2"),
                "No related experiments found for comparison. ",
                html.Br(),
                "Comparison works for experiment variants (e.g., POC v1 vs POC_v2)."
            ], color="info")

        # Load metrics for current and related experiments
        current_metrics = load_metrics(latest_run)

        comparison_cards = []

        for variant, exp_name, exp_path_obj in related_experiments:
            runs_dir = exp_path_obj / "runs"
            if not runs_dir.exists():
                continue

            runs = sorted([r for r in runs_dir.iterdir() if r.is_dir() and not r.name.startswith('.')],
                         key=lambda r: r.stat().st_mtime, reverse=True)

            if not runs:
                continue

            related_run = runs[0]
            related_metrics = load_metrics(related_run)
            related_config = load_config(related_run)

            if not related_metrics:
                continue

            # Calculate comparison metrics
            related_latest = related_metrics[-1]
            current_latest = current_metrics[-1] if current_metrics else {}

            # Progress comparison
            current_iter = current_latest.get('iteration', 0)
            related_iter = related_latest.get('iteration', 0)
            current_max = load_config(latest_run).get('max_iters', 58593)
            related_max = related_config.get('max_iters', 58593)
            current_pct = (current_iter / current_max) * 100
            related_pct = (related_iter / related_max) * 100

            # Performance comparison at similar iterations
            # Find closest iterations
            current_at_30k = next((m for m in current_metrics if m['iteration'] >= 30000), None) if current_metrics else None
            related_at_30k = next((m for m in related_metrics if m['iteration'] >= 30000), None) if related_metrics else None

            comparison_cards.append(
                dbc.Card([
                    dbc.CardHeader([
                        html.H5([
                            html.I(className="bi bi-arrow-left-right me-2"),
                            f"Comparing with: {exp_name}"
                        ], className="mb-0")
                    ]),
                    dbc.CardBody([
                        # Side-by-side progress
                        dbc.Row([
                            dbc.Col([
                                html.H6([
                                    html.I(className="bi bi-file-earmark me-2"),
                                    "Current Experiment"
                                ], className="text-primary mb-3"),
                                dbc.ListGroup([
                                    dbc.ListGroupItem([
                                        html.Strong("Progress: "),
                                        f"{current_iter:,}/{current_max:,} ({current_pct:.1f}%)"
                                    ]),
                                    dbc.ListGroupItem([
                                        html.Strong("Current Loss: "),
                                        f"{current_latest.get('train_loss', 0):.4f}"
                                    ]),
                                    dbc.ListGroupItem([
                                        html.Strong("Current Accuracy: "),
                                        f"{current_latest.get('train_accuracy', 0):.2f}%"
                                    ]),
                                    dbc.ListGroupItem([
                                        html.Strong("LR Decay: "),
                                        "Yes" if 'learning_rate' in current_latest and current_latest.get('learning_rate') < load_config(latest_run).get('learning_rate', 1e-4) else "No"
                                    ])
                                ])
                            ], md=6),
                            dbc.Col([
                                html.H6([
                                    html.I(className="bi bi-file-earmark me-2"),
                                    f"{exp_name}"
                                ], className="text-success mb-3"),
                                dbc.ListGroup([
                                    dbc.ListGroupItem([
                                        html.Strong("Progress: "),
                                        f"{related_iter:,}/{related_max:,} ({related_pct:.1f}%)"
                                    ]),
                                    dbc.ListGroupItem([
                                        html.Strong("Current Loss: "),
                                        f"{related_latest.get('train_loss', 0):.4f}"
                                    ]),
                                    dbc.ListGroupItem([
                                        html.Strong("Current Accuracy: "),
                                        f"{related_latest.get('train_accuracy', 0):.2f}%"
                                    ]),
                                    dbc.ListGroupItem([
                                        html.Strong("LR Decay: "),
                                        "Yes" if 'learning_rate' in related_latest and related_latest.get('learning_rate') < related_config.get('learning_rate', 1e-4) else "No"
                                    ])
                                ])
                            ], md=6)
                        ], className="mb-4"),

                        # Performance at 30K iterations (if available)
                        html.H6("Performance Comparison @ Iteration 30K", className="mt-4 mb-3") if current_at_30k and related_at_30k else None,
                        dbc.Row([
                            dbc.Col([
                                dbc.ListGroup([
                                    dbc.ListGroupItem([
                                        html.Strong("Loss: "),
                                        f"{current_at_30k.get('train_loss', 0):.4f}" if current_at_30k else "N/A"
                                    ]),
                                    dbc.ListGroupItem([
                                        html.Strong("Accuracy: "),
                                        f"{current_at_30k.get('train_accuracy', 0):.2f}%" if current_at_30k else "N/A"
                                    ])
                                ])
                            ], md=6),
                            dbc.Col([
                                dbc.ListGroup([
                                    dbc.ListGroupItem([
                                        html.Strong("Loss: "),
                                        f"{related_at_30k.get('train_loss', 0):.4f}" if related_at_30k else "N/A"
                                    ]),
                                    dbc.ListGroupItem([
                                        html.Strong("Accuracy: "),
                                        f"{related_at_30k.get('train_accuracy', 0):.2f}%" if related_at_30k else "N/A"
                                    ])
                                ])
                            ], md=6)
                        ]) if current_at_30k and related_at_30k else None,

                        # Overlay charts
                        html.H6("Loss Comparison", className="mt-4 mb-3"),
                        dcc.Graph(figure=create_comparison_loss_chart(
                            current_metrics, related_metrics,
                            Path(exp_path).name, exp_name
                        )),

                        html.H6("Accuracy Comparison", className="mt-4 mb-3"),
                        dcc.Graph(figure=create_comparison_accuracy_chart(
                            current_metrics, related_metrics,
                            Path(exp_path).name, exp_name
                        ))
                    ])
                ], className="mb-3")
            )

        return html.Div(comparison_cards)

    return html.Div("Unknown tab")
