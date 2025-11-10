"""
Live 3D Neuron Activation Viewer

Interactive visualization showing real-time neuron activations with text input.
Critical for Layer 0 constraint experiments (spiral vs random strategies).
"""

from pathlib import Path
from typing import Dict, List, Optional
import torch
import torch.nn.functional as F
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import html, dcc
import dash_bootstrap_components as dbc

# Add BDH to path
import sys
bdh_root = Path(__file__).parent.parent.parent.parent.parent
sys.path.insert(0, str(bdh_root))
from bdh import BDH, BDHConfig


class Live3DViewer:
    """
    Interactive 3D visualization of neuron activations.

    Allows typing text to see which neurons activate in real-time.
    Critical for understanding Layer 0 constraint behavior.
    """

    def __init__(self, checkpoint_path: Optional[Path] = None):
        """Initialize viewer with optional checkpoint."""
        self.checkpoint_path = checkpoint_path
        self.model = None
        self.config = None
        self.activations = {}

        if checkpoint_path and checkpoint_path.exists():
            self.load_checkpoint(checkpoint_path)

    def load_checkpoint(self, checkpoint_path: Path):
        """Load model from checkpoint."""
        try:
            checkpoint = torch.load(checkpoint_path, map_location='cpu')
            self.config = checkpoint.get('config')

            # Create model with config
            if isinstance(self.config, dict):
                config_obj = BDHConfig(**self.config)
            else:
                config_obj = self.config

            self.model = BDH(config_obj)
            self.model.load_state_dict(checkpoint['model_state_dict'])
            self.model.eval()

            return True
        except Exception as e:
            print(f"Error loading checkpoint: {e}")
            return False

    def capture_activations(self, input_text: str) -> Dict[str, Dict]:
        """
        Capture layer-wise activations for given input text.

        Returns dict of {layer_name: {'mean', 'max', 'sparsity', 'activations'}}
        """
        if not self.model:
            return {}

        # Encode text to bytes
        input_bytes = input_text.encode('utf-8', errors='ignore')[:256]
        # Pad to sequence length
        input_ids = list(input_bytes) + [0] * (256 - len(input_bytes))
        input_tensor = torch.tensor([input_ids], dtype=torch.long)

        activations = {}

        with torch.no_grad():
            C = self.model.config
            B, T = input_tensor.size()
            nh = C.n_head
            D = C.n_embd
            N = D * C.mlp_internal_dim_multiplier // nh

            x = self.model.embed(input_tensor).unsqueeze(1)
            x = self.model.ln(x)

            # Capture activations at each layer
            for level in range(C.n_layer):
                x_latent = x @ self.model.encoder
                x_sparse = F.relu(x_latent)

                # Flatten to get all neuron activations
                act_flat = x_sparse.reshape(-1)
                act_numpy = act_flat.numpy()

                activations[f'L{level}'] = {
                    'mean': float(act_flat.mean().item()),
                    'max': float(act_flat.max().item()),
                    'sparsity': float((act_flat == 0).float().mean().item() * 100),
                    'activations': act_numpy,  # Full activation values
                    'top_neurons': np.argsort(act_numpy)[-256:][::-1]  # Top 256 neurons
                }

                # Continue forward pass
                yKV = self.model.attn(Q=x_sparse, K=x_sparse, V=x)
                yKV = self.model.ln(yKV)
                y_latent = yKV @ self.model.encoder_v
                y_sparse = F.relu(y_latent)
                xy_sparse = x_sparse * y_sparse
                xy_sparse = self.model.drop(xy_sparse)

                yMLP = (
                    xy_sparse.transpose(1, 2).reshape(B, 1, T, N * nh) @ self.model.decoder
                )
                y = self.model.ln(yMLP)
                x = self.model.ln(x + y)

        return activations

    def create_3d_neuron_viz(self, layer_activations: Dict[str, Dict], layer: int = 0) -> go.Figure:
        """
        Create 3D scatter plot of neuron activations for a specific layer.

        Neurons colored by activation strength, sized by importance.
        """
        layer_key = f'L{layer}'

        if layer_key not in layer_activations:
            # Empty plot
            fig = go.Figure()
            fig.update_layout(
                title=f"Layer {layer} - No Data Available",
                template="plotly_dark",
                height=600
            )
            return fig

        act_data = layer_activations[layer_key]
        activations = act_data['activations']

        # Get activation threshold for non-zero neurons
        threshold = 0.01  # Only show neurons with significant activation
        active_mask = activations > threshold
        active_indices = np.where(active_mask)[0]
        active_values = activations[active_mask]

        if len(active_indices) == 0:
            # No active neurons
            fig = go.Figure()
            fig.update_layout(
                title=f"Layer {layer} - No Active Neurons (all < {threshold})",
                template="plotly_dark",
                height=600
            )
            return fig

        # Create 3D positions (arrange in grid)
        total_neurons = len(activations)
        grid_size = int(np.ceil(np.cbrt(total_neurons)))

        positions_3d = []
        for idx in active_indices:
            z = idx // (grid_size * grid_size)
            remainder = idx % (grid_size * grid_size)
            y = remainder // grid_size
            x = remainder % grid_size
            positions_3d.append([x, y, z])

        positions_3d = np.array(positions_3d)

        # Create 3D scatter plot
        fig = go.Figure()

        fig.add_trace(go.Scatter3d(
            x=positions_3d[:, 0],
            y=positions_3d[:, 1],
            z=positions_3d[:, 2],
            mode='markers',
            marker=dict(
                size=5 + active_values * 10,  # Size by activation
                color=active_values,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Activation"),
                line=dict(color='white', width=0.5)
            ),
            text=[f"Neuron {idx}<br>Activation: {val:.3f}"
                  for idx, val in zip(active_indices, active_values)],
            hovertemplate='%{text}<extra></extra>',
            name=f'Layer {layer}'
        ))

        # Strategy annotation
        strategy = self.config.get('layer0_strategy', 'unknown') if layer == 0 else 'standard'
        strategy_text = f"Layer 0 Strategy: {strategy.upper()}" if layer == 0 else ""

        fig.update_layout(
            title=f"Layer {layer} Neuron Activations (3D)<br>" +
                  f"<sub>Active: {len(active_indices)}/{total_neurons} neurons | " +
                  f"Mean: {act_data['mean']:.3f} | Max: {act_data['max']:.3f} | " +
                  f"Sparsity: {act_data['sparsity']:.1f}%</sub><br>" +
                  (f"<sub>{strategy_text}</sub>" if strategy_text else ""),
            scene=dict(
                xaxis_title="X",
                yaxis_title="Y",
                zaxis_title="Z",
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.5)
                )
            ),
            template="plotly_dark",
            height=600,
            hovermode='closest'
        )

        return fig

    def create_layer_comparison_heatmap(self, layer_activations: Dict[str, Dict]) -> go.Figure:
        """
        Create heatmap comparing activation patterns across all layers.
        """
        if not layer_activations:
            fig = go.Figure()
            fig.update_layout(title="No activation data available", template="plotly_dark")
            return fig

        # Get all layers
        layer_names = sorted(layer_activations.keys())

        # Create heatmap data
        metrics = ['mean', 'max', 'sparsity']
        heatmap_data = []

        for metric in metrics:
            row = [layer_activations[ln][metric] for ln in layer_names]
            heatmap_data.append(row)

        fig = go.Figure(data=go.Heatmap(
            z=heatmap_data,
            x=layer_names,
            y=['Mean Activation', 'Max Activation', 'Sparsity %'],
            colorscale='RdYlGn_r',
            text=[[f"{val:.2f}" for val in row] for row in heatmap_data],
            texttemplate='%{text}',
            textfont={"size": 12},
            colorbar=dict(title="Value")
        ))

        fig.update_layout(
            title="Layer Activation Comparison",
            xaxis_title="Layer",
            template="plotly_dark",
            height=400
        )

        return fig


def create_3d_viewer_content(experiment_path: Path, metadata: Dict) -> html.Div:
    """
    Create the interactive 3D viewer tab content.

    Includes:
    - Text input for live inference
    - 3D neuron visualization
    - Layer comparison heatmap
    - Layer 0 spotlight (critical for current experiments)
    """
    latest_run = metadata.get('latest_run')

    if not latest_run:
        return dbc.Alert([
            html.H5("No Training Runs Yet", className="alert-heading"),
            html.P("Start training to generate checkpoints for 3D visualization."),
        ], color="info")

    # Find latest checkpoint
    checkpoints_dir = latest_run / "checkpoints"
    latest_checkpoint = None

    if checkpoints_dir.exists():
        checkpoints = sorted(checkpoints_dir.glob("checkpoint_latest.pt"))
        if not checkpoints:
            checkpoints = sorted(checkpoints_dir.glob("checkpoint_iter_*.pt"), reverse=True)
        if checkpoints:
            latest_checkpoint = checkpoints[0]

    if not latest_checkpoint:
        return dbc.Alert([
            html.H5("No Checkpoints Available", className="alert-heading"),
            html.P("Training is running but no checkpoints have been saved yet."),
            html.P("Checkpoints are typically saved every 5000 iterations."),
        ], color="warning")

    return html.Div([
        # Header with checkpoint info
        dbc.Alert([
            html.H5("🧠 Live 3D Neuron Activation Viewer", className="mb-2"),
            html.P([
                "Loaded checkpoint: ",
                html.Code(latest_checkpoint.name, className="text-white"),
            ], className="mb-0 small"),
            html.P([
                "Type text below to see which neurons activate in real-time. ",
                html.Strong("Layer 0 visualization is critical"),
                " for understanding the 256-neuron constraint (spiral vs random)."
            ], className="mb-0 small text-muted")
        ], color="primary", className="mb-4"),

        # Text input section
        dbc.Card([
            dbc.CardHeader(html.H5("Interactive Text Input", className="mb-0")),
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        dbc.Label("Enter text to visualize activations:", className="fw-bold"),
                        dbc.Textarea(
                            id='3d-text-input',
                            placeholder="Type something... (e.g., 'Hello world', '2 + 2 = 4', or any text)",
                            value="Hello world",
                            rows=3,
                            className="mb-2"
                        ),
                        dbc.Button(
                            "Update Visualization",
                            id='3d-update-btn',
                            color="primary",
                            size="lg",
                            className="w-100"
                        )
                    ], md=12)
                ])
            ])
        ], className="mb-4"),

        # Layer selector
        dbc.Card([
            dbc.CardBody([
                dbc.Row([
                    dbc.Col([
                        dbc.Label("Select Layer:", className="fw-bold"),
                        dcc.Slider(
                            id='3d-layer-selector',
                            min=0,
                            max=5,  # Will be updated dynamically
                            step=1,
                            value=0,
                            marks={i: f'L{i}' for i in range(6)},
                            tooltip={"placement": "bottom", "always_visible": True}
                        )
                    ], md=12)
                ])
            ])
        ], className="mb-4"),

        # Visualization area
        dcc.Loading(
            id="3d-viz-loading",
            type="default",
            children=[
                html.Div(id='3d-viz-content', children=[
                    dbc.Alert("Click 'Update Visualization' to start", color="info")
                ])
            ]
        ),

        # Hidden div to store checkpoint path
        html.Div(id='3d-checkpoint-path', children=str(latest_checkpoint), style={'display': 'none'})
    ])
