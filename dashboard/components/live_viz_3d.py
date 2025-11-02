"""
Live 3D Visualization Component for BDH Model

Provides interactive 3D visualizations of model architecture, activations, and attention.
Configured for 6-layer BDH model with 256 embedding dimensions and 4 attention heads.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import torch
import torch.nn.functional as F
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


# Model Configuration - BDH 6-layer architecture
MODEL_CONFIG = {
    'n_layer': 6,
    'n_embd': 256,
    'n_head': 4,
    'vocab_size': 256,
    'block_size': 512
}


class BDH3DVisualizer:
    """
    3D Visualizer for BDH model architecture and activations.

    Supports:
    - 3D architecture visualization
    - Real-time activation display
    - Attention flow visualization
    - Layer-by-layer neuron inspection
    """

    def __init__(self, checkpoint_path: Optional[Path] = None):
        """
        Initialize the visualizer.

        Args:
            checkpoint_path: Optional path to model checkpoint for loading weights
        """
        self.config = MODEL_CONFIG
        self.checkpoint_path = checkpoint_path
        self.model_state = None
        self.current_activations = None

        if checkpoint_path and checkpoint_path.exists():
            self._load_checkpoint()

    def _load_checkpoint(self):
        """Load model checkpoint for visualization."""
        try:
            checkpoint = torch.load(self.checkpoint_path, map_location='cpu')
            self.model_state = checkpoint.get('model_state_dict', checkpoint)
        except Exception as e:
            print(f"Warning: Could not load checkpoint: {e}")
            self.model_state = None

    def create_architecture_3d(self) -> go.Figure:
        """
        Create 3D visualization of model architecture.

        Returns:
            Plotly 3D figure showing layer structure
        """
        n_layer = self.config['n_layer']
        n_embd = self.config['n_embd']
        n_head = self.config['n_head']

        fig = go.Figure()

        # Layer positions in 3D space
        layer_spacing = 2.0
        neuron_radius = 0.05

        # Color scheme for different layer types
        colors = {
            'embedding': '#3498db',  # Blue
            'transformer': '#2ecc71',  # Green
            'attention': '#e74c3c',  # Red
            'ffn': '#f39c12',  # Orange
            'output': '#9b59b6'  # Purple
        }

        # 1. Embedding layer (input)
        self._add_layer_sphere(fig, 0, n_embd, colors['embedding'], "Embedding")

        # 2. Transformer blocks (6 layers)
        for i in range(n_layer):
            z = (i + 1) * layer_spacing

            # Multi-head attention
            self._add_layer_sphere(fig, z, n_head * 64, colors['attention'],
                                 f"L{i} Attention (4 heads)")

            # Feed-forward network
            self._add_layer_sphere(fig, z + 0.5, n_embd * 4, colors['ffn'],
                                 f"L{i} FFN")

        # 3. Output layer
        final_z = (n_layer + 1) * layer_spacing
        self._add_layer_sphere(fig, final_z, self.config['vocab_size'],
                              colors['output'], "Output Logits")

        # Add connections between layers
        self._add_connections(fig, n_layer, layer_spacing)

        # Layout
        fig.update_layout(
            title=f"BDH Model Architecture ({n_layer} Layers, {n_embd}D Embedding)",
            scene=dict(
                xaxis_title="Width",
                yaxis_title="Depth",
                zaxis_title="Layer",
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.2)
                ),
                aspectmode='manual',
                aspectratio=dict(x=1, y=1, z=2)
            ),
            showlegend=True,
            height=800,
            template='plotly_white'
        )

        return fig

    def _add_layer_sphere(self, fig: go.Figure, z: float, n_neurons: int,
                         color: str, name: str):
        """Add a layer as a 3D sphere cluster."""
        # Sample neurons to visualize (max 100 for performance)
        n_sample = min(n_neurons, 100)

        # Create sphere of neurons
        phi = np.random.uniform(0, np.pi, n_sample)
        theta = np.random.uniform(0, 2*np.pi, n_sample)
        radius = 1.0

        x = radius * np.sin(phi) * np.cos(theta)
        y = radius * np.sin(phi) * np.sin(theta)
        z_pos = np.full(n_sample, z)

        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z_pos,
            mode='markers',
            marker=dict(
                size=3,
                color=color,
                opacity=0.7
            ),
            name=name,
            text=[f"{name}<br>Neuron {i}/{n_neurons}" for i in range(n_sample)],
            hoverinfo='text'
        ))

    def _add_connections(self, fig: go.Figure, n_layer: int, spacing: float):
        """Add connection lines between layers."""
        x_conn = [0, 0]
        y_conn = [0, 0]

        for i in range(n_layer + 1):
            z_start = i * spacing
            z_end = (i + 1) * spacing
            z_conn = [z_start, z_end]

            fig.add_trace(go.Scatter3d(
                x=x_conn, y=y_conn, z=z_conn,
                mode='lines',
                line=dict(color='gray', width=2, dash='dash'),
                showlegend=False,
                hoverinfo='skip'
            ))

    def create_activation_3d(self, input_text: str) -> go.Figure:
        """
        Create 3D visualization of activations for input text.

        Args:
            input_text: Input text to visualize activations for

        Returns:
            Plotly 3D figure showing layer activations
        """
        if not self.model_state:
            return self._create_placeholder("Load checkpoint to see activations")

        # For now, simulate activations
        # TODO: Integrate with actual model forward pass
        n_layer = self.config['n_layer']
        n_embd = self.config['n_embd']

        # Simulate activation patterns
        activations = []
        for i in range(n_layer):
            # Decay pattern: higher layers have lower average activation
            mean_act = 0.5 * (1 - i / n_layer)
            act = np.random.normal(mean_act, 0.2, n_embd)
            activations.append(np.clip(act, 0, 1))

        activations = np.array(activations)

        # Create 3D heatmap
        fig = go.Figure(data=go.Surface(
            z=activations,
            colorscale='Viridis',
            colorbar=dict(title="Activation")
        ))

        fig.update_layout(
            title=f"Layer Activations: '{input_text}'",
            scene=dict(
                xaxis_title="Embedding Dimension",
                yaxis_title="Layer",
                zaxis_title="Activation",
                camera=dict(eye=dict(x=1.5, y=-1.5, z=1.2))
            ),
            height=700,
            template='plotly_white'
        )

        return fig

    def create_attention_flow_3d(self, layer_idx: int = 0) -> go.Figure:
        """
        Create 3D visualization of attention flow for a specific layer.

        Args:
            layer_idx: Layer index to visualize (0 to n_layer-1)

        Returns:
            Plotly 3D figure showing attention patterns
        """
        if not self.model_state:
            return self._create_placeholder("Load checkpoint to see attention")

        # Simulate attention matrix (4 heads, seq_len x seq_len)
        seq_len = 20  # Simulate 20 tokens
        n_head = self.config['n_head']

        fig = make_subplots(
            rows=2, cols=2,
            subplot_titles=[f"Head {i+1}" for i in range(n_head)],
            specs=[[{'type': 'surface'}, {'type': 'surface'}],
                   [{'type': 'surface'}, {'type': 'surface'}]]
        )

        for head in range(n_head):
            # Simulate attention pattern (causal mask + some structure)
            attn = np.tril(np.random.rand(seq_len, seq_len))
            attn = attn / (attn.sum(axis=1, keepdims=True) + 1e-9)  # Normalize

            row = head // 2 + 1
            col = head % 2 + 1

            fig.add_trace(
                go.Surface(z=attn, colorscale='Blues', showscale=(head==0)),
                row=row, col=col
            )

        fig.update_layout(
            title=f"Attention Patterns - Layer {layer_idx}",
            height=800,
            template='plotly_white'
        )

        return fig

    def create_neuron_detail_3d(self, layer_idx: int,
                               neuron_range: Tuple[int, int] = (0, 64)) -> go.Figure:
        """
        Create detailed 3D view of specific neurons in a layer.

        Args:
            layer_idx: Layer index
            neuron_range: Range of neurons to display (start, end)

        Returns:
            Plotly 3D figure showing neuron details
        """
        start, end = neuron_range
        n_neurons = end - start

        # Simulate neuron weights and activations
        neurons = np.random.randn(n_neurons, 3)  # 3D position based on PCA
        activations = np.random.rand(n_neurons)

        fig = go.Figure(data=go.Scatter3d(
            x=neurons[:, 0],
            y=neurons[:, 1],
            z=neurons[:, 2],
            mode='markers',
            marker=dict(
                size=8,
                color=activations,
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Activation")
            ),
            text=[f"Neuron {i+start}" for i in range(n_neurons)],
            hoverinfo='text'
        ))

        fig.update_layout(
            title=f"Layer {layer_idx} Neurons {start}-{end}",
            scene=dict(
                xaxis_title="PC1",
                yaxis_title="PC2",
                zaxis_title="PC3",
                camera=dict(eye=dict(x=1.3, y=1.3, z=1.3))
            ),
            height=700,
            template='plotly_white'
        )

        return fig

    def create_weight_matrix_3d(self, layer_idx: int,
                               matrix_type: str = 'attention') -> go.Figure:
        """
        Create 3D surface plot of weight matrices.

        Args:
            layer_idx: Layer index
            matrix_type: Type of matrix ('attention', 'ffn_in', 'ffn_out')

        Returns:
            Plotly 3D figure showing weight matrix
        """
        n_embd = self.config['n_embd']

        # Simulate weight matrix
        if matrix_type == 'attention':
            weights = np.random.randn(n_embd, n_embd) * 0.02
        elif matrix_type == 'ffn_in':
            weights = np.random.randn(n_embd, n_embd * 4) * 0.02
        else:  # ffn_out
            weights = np.random.randn(n_embd * 4, n_embd) * 0.02

        fig = go.Figure(data=go.Surface(
            z=weights,
            colorscale='RdBu',
            colorbar=dict(title="Weight"),
            zmid=0
        ))

        fig.update_layout(
            title=f"Layer {layer_idx} {matrix_type.upper()} Weights",
            scene=dict(
                xaxis_title="Input Dim",
                yaxis_title="Output Dim",
                zaxis_title="Weight Value",
                camera=dict(eye=dict(x=1.5, y=-1.5, z=1.2))
            ),
            height=700,
            template='plotly_white'
        )

        return fig

    def _create_placeholder(self, message: str) -> go.Figure:
        """Create placeholder figure with message."""
        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color='gray')
        )
        fig.update_layout(
            xaxis=dict(visible=False),
            yaxis=dict(visible=False),
            height=600,
            template='plotly_white'
        )
        return fig


def create_model_overview_card(config: Dict) -> go.Figure:
    """
    Create a visual card showing model statistics.

    Args:
        config: Model configuration dictionary

    Returns:
        Plotly figure with model stats
    """
    # Calculate parameters
    n_layer = config['n_layer']
    n_embd = config['n_embd']
    n_head = config['n_head']
    vocab_size = config['vocab_size']

    # Embedding parameters
    params_emb = vocab_size * n_embd

    # Per-layer parameters (attention + FFN)
    params_attn = n_embd * n_embd * 4  # Q, K, V, O projections
    params_ffn = n_embd * n_embd * 4 * 2  # Up-project and down-project
    params_layer = params_attn + params_ffn

    # Total
    total_params = params_emb + (params_layer * n_layer) + (vocab_size * n_embd)

    # Create bar chart of parameters by component
    components = ['Embedding', 'Attention (all)', 'FFN (all)', 'Output']
    params = [
        params_emb,
        params_attn * n_layer,
        params_ffn * n_layer,
        vocab_size * n_embd
    ]

    fig = go.Figure(data=go.Bar(
        x=components,
        y=params,
        marker_color=['#3498db', '#e74c3c', '#f39c12', '#9b59b6'],
        text=[f"{p/1e6:.1f}M" for p in params],
        textposition='auto'
    ))

    fig.update_layout(
        title=f"Model Parameters: {total_params/1e6:.1f}M total<br>" +
              f"{n_layer} layers × {n_embd}D × {n_head} heads",
        yaxis_title="Parameters",
        height=400,
        template='plotly_white',
        showlegend=False
    )

    return fig
