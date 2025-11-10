"""
Per-Experiment Inference Tab

Chat interface with live activation visualization for testing trained checkpoints
within a specific experiment context.
"""

from pathlib import Path
from typing import Dict, List, Optional
import torch
import gc

from dash import html, dcc
import dash_bootstrap_components as dbc
import plotly.graph_objs as go


def get_available_devices() -> List[Dict[str, str]]:
    """
    Detect all available GPUs + CPU dynamically.

    Returns:
        List of device options: [{'label': 'CPU', 'value': 'cpu'}, ...]
    """
    devices = [{'label': 'CPU', 'value': 'cpu'}]

    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            name = torch.cuda.get_device_name(i)
            devices.append({
                'label': f'GPU {i}: {name}',
                'value': f'cuda:{i}'
            })

    return devices


def get_default_device() -> str:
    """Get default device (GPU 0 if available, else CPU)."""
    return 'cuda:0' if torch.cuda.is_available() else 'cpu'


def get_available_checkpoints(experiment_dir: Path, run_id: str) -> List[Dict[str, str]]:
    """
    Find all checkpoints for this experiment run.

    Args:
        experiment_dir: Path to experiment directory
        run_id: Run ID (timestamp)

    Returns:
        List of checkpoint options: [{'label': 'iter_005000', 'value': '/path/to/checkpoint'}, ...]
    """
    checkpoints_dir = experiment_dir / 'runs' / run_id / 'checkpoints'

    if not checkpoints_dir.exists():
        return []

    checkpoints = []
    for ckpt_file in sorted(checkpoints_dir.glob('*.pt')):
        checkpoints.append({
            'label': ckpt_file.stem,  # e.g., "iter_005000"
            'value': str(ckpt_file)
        })

    return checkpoints


def create_inference_tab(experiment_dir: Path, run_id: str, config: Dict) -> html.Div:
    """
    Create inference tab layout with chat interface and activation visualization.

    Args:
        experiment_dir: Path to experiment directory
        run_id: Run ID (timestamp)
        config: Model configuration

    Returns:
        html.Div containing the inference tab layout
    """
    devices = get_available_devices()
    default_device = get_default_device()
    checkpoints = get_available_checkpoints(experiment_dir, run_id)

    n_layers = config.get('model', {}).get('n_layer', 12)

    return html.Div([
        # Status/Info Row
        dbc.Row([
            dbc.Col([
                dbc.Alert([
                    html.H5("💬 Inference Testing", className="alert-heading"),
                    html.P([
                        "Test your trained model with real-time activation visualization. ",
                        "Select a checkpoint and device to get started."
                    ], className="mb-0")
                ], color="info", className="mb-3")
            ])
        ]),

        # Split-Screen Layout (50/50)
        dbc.Row([
            # Left Half: Chat Interface
            dbc.Col([
                # Model Controls
                dbc.Card([
                    dbc.CardHeader(html.H5("Model Configuration", className="mb-0")),
                    dbc.CardBody([
                        # Device Selector
                        html.Label("Device:", className="form-label fw-bold"),
                        dcc.Dropdown(
                            id='inference-device-selector',
                            options=devices,
                            value=default_device,
                            clearable=False,
                            className="mb-3"
                        ),

                        # Checkpoint Selector
                        html.Label("Checkpoint:", className="form-label fw-bold"),
                        dcc.Dropdown(
                            id='inference-checkpoint-selector',
                            options=checkpoints,
                            value=checkpoints[0]['value'] if checkpoints else None,
                            clearable=False,
                            className="mb-3"
                        ),

                        # Load/Unload Buttons
                        dbc.ButtonGroup([
                            dbc.Button(
                                "Load Model",
                                id='inference-load-btn',
                                color="primary",
                                className="me-2"
                            ),
                            dbc.Button(
                                "Unload Model",
                                id='inference-unload-btn',
                                color="danger",
                                outline=True
                            )
                        ], className="d-grid")
                    ])
                ], className="mb-3"),

                # Model Status
                html.Div(id='inference-model-status', className="mb-3"),

                # Chat History
                dbc.Card([
                    dbc.CardHeader(html.H5("Chat History", className="mb-0")),
                    dbc.CardBody([
                        html.Div(
                            id='inference-chat-history',
                            style={
                                'height': '400px',
                                'overflowY': 'scroll',
                                'border': '1px solid #dee2e6',
                                'borderRadius': '4px',
                                'padding': '10px',
                                'backgroundColor': '#f8f9fa'
                            },
                            children=[
                                html.P("Chat history will appear here...", className="text-muted")
                            ]
                        )
                    ])
                ], className="mb-3"),

                # Input Area
                dbc.Card([
                    dbc.CardBody([
                        dbc.Textarea(
                            id='inference-user-input',
                            placeholder='Type your message here...',
                            style={'height': '100px'},
                            className="mb-2"
                        ),
                        dbc.ButtonGroup([
                            dbc.Button(
                                "Send",
                                id='inference-send-btn',
                                color="success",
                                className="me-2",
                                disabled=True
                            ),
                            dbc.Button(
                                "Clear Chat",
                                id='inference-clear-btn',
                                color="secondary",
                                outline=True
                            )
                        ])
                    ])
                ])

            ], md=6),

            # Right Half: Live Activation Visualization
            dbc.Col([
                # Activation Summary Stats
                dbc.Card([
                    dbc.CardHeader(html.H5("Layer Activation Summary", className="mb-0")),
                    dbc.CardBody([
                        dbc.Row([
                            dbc.Col([
                                html.Div([
                                    html.H6("Dominant Layer", className="text-muted mb-1"),
                                    html.H3(id='inference-dominant-layer', children="—", className="mb-0")
                                ])
                            ], md=4),
                            dbc.Col([
                                html.Div([
                                    html.H6("Active Neurons", className="text-muted mb-1"),
                                    html.H3(id='inference-active-neurons', children="—", className="mb-0")
                                ])
                            ], md=4),
                            dbc.Col([
                                html.Div([
                                    html.H6("GPU Memory", className="text-muted mb-1"),
                                    html.H3(id='inference-gpu-memory', children="—", className="mb-0")
                                ])
                            ], md=4)
                        ])
                    ])
                ], className="mb-3"),

                # Activation Chart
                dbc.Card([
                    dbc.CardHeader(html.H5("Live Layer Activations", className="mb-0")),
                    dbc.CardBody([
                        dcc.Graph(
                            id='inference-activation-chart',
                            figure=create_empty_activation_chart(n_layers),
                            config={'displayModeBar': False}
                        )
                    ])
                ], className="mb-3"),

                # Layer Breakdown Table
                dbc.Card([
                    dbc.CardHeader(html.H5("Layer Breakdown", className="mb-0")),
                    dbc.CardBody([
                        html.Div(id='inference-layer-breakdown', children=[
                            html.P("Run inference to see layer-by-layer breakdown...", className="text-muted")
                        ])
                    ])
                ])

            ], md=6)
        ]),

        # Hidden divs to store experiment context
        html.Div(id='inference-experiment-context', children=str(experiment_dir), style={'display': 'none'}),
        html.Div(id='inference-run-id', children=run_id, style={'display': 'none'}),

        # Loading overlay
        dcc.Loading(
            id='inference-loading',
            type='circle',
            children=html.Div(id='inference-loading-output')
        )
    ])


def create_empty_activation_chart(n_layers: int = 12) -> go.Figure:
    """Create empty activation chart placeholder."""
    fig = go.Figure()

    fig.add_annotation(
        text="Run inference to see layer activations",
        xref="paper", yref="paper",
        x=0.5, y=0.5,
        showarrow=False,
        font=dict(size=16, color='gray')
    )

    fig.update_layout(
        xaxis_title=f'Layer (0-{n_layers-1})',
        yaxis_title='Active Neuron Count',
        template='plotly_white',
        height=400
    )

    return fig


def create_activation_chart(layer_stats: Dict, n_layers: int = 12) -> go.Figure:
    """
    Create activation chart from layer statistics.

    Args:
        layer_stats: Dictionary with layer activation stats
        n_layers: Number of layers in model

    Returns:
        Plotly figure with dual-axis chart
    """
    if not layer_stats:
        return create_empty_activation_chart(n_layers)

    layers = list(range(n_layers))
    active_counts = [layer_stats.get(f'layer_{i}_active_neurons', 0) for i in layers]
    magnitudes = [layer_stats.get(f'layer_{i}_activation', 0) for i in layers]

    # Create figure with secondary y-axis
    fig = go.Figure()

    # Active neuron counts (bars)
    fig.add_trace(go.Bar(
        x=layers,
        y=active_counts,
        name='Active Neurons',
        marker_color='#3498db',
        yaxis='y'
    ))

    # Activation magnitude (line)
    fig.add_trace(go.Scatter(
        x=layers,
        y=magnitudes,
        name='Mean Magnitude',
        mode='lines+markers',
        line=dict(color='#e74c3c', width=3),
        yaxis='y2'
    ))

    # Add 256 primitives reference line
    fig.add_hline(
        y=256,
        line_dash="dash",
        line_color="#2ecc71",
        annotation_text="256 Primitives Hypothesis",
        annotation_position="right",
        yref='y'
    )

    # Update layout with dual axes
    fig.update_layout(
        title='Layer Activations (Current Inference)',
        xaxis_title='Layer',
        yaxis=dict(
            title=dict(text='Active Neuron Count', font=dict(color='#3498db')),
            tickfont=dict(color='#3498db')
        ),
        yaxis2=dict(
            title=dict(text='Mean Activation Magnitude', font=dict(color='#e74c3c')),
            tickfont=dict(color='#e74c3c'),
            overlaying='y',
            side='right'
        ),
        hovermode='x unified',
        template='plotly_white',
        height=400,
        showlegend=True,
        legend=dict(x=0.02, y=0.98)
    )

    return fig
