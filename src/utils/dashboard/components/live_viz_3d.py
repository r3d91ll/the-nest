"""
Live 3D Visualization Component for BDH Model

Provides interactive 3D visualizations of model architecture, activations, and attention.
Dynamically adapts to any BDH model configuration.

Uses pedagogy primitive to correctly visualize Layer 0 constraint (if enabled).
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple
import sys
import torch
import torch.nn.functional as F
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Import pedagogy primitive from src/utils/ (same directory level as dashboard/)
utils_parent = Path(__file__).parent.parent.parent  # This is src/utils/
sys.path.insert(0, str(utils_parent))
import pedagogy_schema
PedagogyPrimitive = pedagogy_schema.PedagogyPrimitive


class BDH3DVisualizer:
    """
    3D Visualizer for BDH model architecture and activations.

    Supports:
    - 3D architecture visualization
    - Real-time activation display
    - Attention flow visualization
    - Layer-by-layer neuron inspection
    """

    def __init__(self, checkpoint_path: Optional[Path] = None,
                 model_config: Optional[Dict] = None,
                 pedagogy: Optional[PedagogyPrimitive] = None):
        """
        Initialize the visualizer.

        Args:
            checkpoint_path: Optional path to model checkpoint for loading weights
            model_config: Model configuration dict with keys: n_layer, n_embd, n_head, vocab_size, block_size
            pedagogy: Pedagogy primitive (training strategy) - determines Layer 0 visualization
        """
        # Use provided config or default fallback
        self.config = model_config if model_config else {
            'n_layer': 6,
            'n_embd': 256,
            'n_head': 4,
            'vocab_size': 256,
            'block_size': 512
        }
        self.checkpoint_path = checkpoint_path
        self.pedagogy = pedagogy if pedagogy else PedagogyPrimitive.default_unconstrained()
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
        Create 3D visualization of BDH model architecture.

        Uses pedagogy primitive to determine Layer 0 visualization:
        - If layer0_constraint.enabled: Shows constrained 256 center neurons (brainstem)
        - If not enabled: Shows unconstrained full layer

        Returns:
            Plotly 3D figure showing layer structure
        """
        n_layer = self.config['n_layer']
        n_embd = self.config['n_embd']
        n_head = self.config['n_head']
        mlp_mult = self.config.get('mlp_internal_dim_multiplier', 4)

        # Calculate actual BDH architecture neuron counts
        neurons_per_head = (mlp_mult * n_embd) // n_head  # e.g., 128*1024/16 = 8192
        neurons_per_layer = n_head * neurons_per_head  # e.g., 16 * 8192 = 131,072

        fig = go.Figure()

        # Color scheme
        colors = {
            'layer0_constrained': '#e74c3c',  # Red - constrained 256 neurons
            'layer0_inactive': '#95a5a6',  # Gray - inactive neurons
            'layer0_unconstrained': '#3498db',  # Blue - unconstrained (same as upper layers)
            'upper_layers': '#3498db',  # Blue - spreading layers
            'embedding': '#9b59b6'  # Purple
        }

        # 1. Embedding layer (input)
        self._add_layer_sphere(fig, 0, n_embd, colors['embedding'],
                              f"Embedding ({n_embd}D)")

        # 2. Layer 0 - Check pedagogy for constraint
        z_layer0 = 1.0
        if self.pedagogy.layer0_constraint.enabled:
            # CONSTRAINED: Show 256 center neurons (brainstem)
            self._add_constrained_layer0(fig, z_layer0, neurons_per_layer, colors)
        else:
            # UNCONSTRAINED: Show full layer (same as upper layers)
            self._add_spreading_layer(fig, z_layer0, neurons_per_layer,
                                     colors['layer0_unconstrained'],
                                     f"L0 ({neurons_per_layer:,} neurons) - Unconstrained",
                                     spread_factor=1.0)

        # 3. Upper layers (1 to n_layer-1) - Progressive spreading
        for i in range(1, n_layer):
            z = 1.0 + i * 1.0

            # Spreading factor: wider spread in upper layers
            spread_factor = 1.0 + (i / n_layer) * 2.0

            self._add_spreading_layer(fig, z, neurons_per_layer,
                                     colors['upper_layers'],
                                     f"L{i} ({neurons_per_layer:,} neurons)",
                                     spread_factor)

        # 4. Output layer
        final_z = 1.0 + n_layer * 1.0
        self._add_layer_sphere(fig, final_z, self.config['vocab_size'],
                              '#2ecc71', f"Output ({self.config['vocab_size']} tokens)")

        # Calculate total parameters
        total_params = self._calculate_params()

        # Title - show actual pedagogy state
        if self.pedagogy.layer0_constraint.enabled:
            layer0_desc = f"<b>Layer 0: {self.pedagogy.layer0_constraint.center_neurons} center neurons (brainstem constraint - {self.pedagogy.layer0_constraint.strategy})</b>"
        else:
            layer0_desc = f"<b>Layer 0: {neurons_per_layer:,} neurons (UNCONSTRAINED)</b>"

        # Layout
        fig.update_layout(
            title=f"BDH Architecture: {total_params/1e6:.0f}M params<br>" +
                  f"{n_layer} layers × {neurons_per_layer:,} neurons/layer<br>" +
                  layer0_desc,
            scene=dict(
                xaxis_title="Width (neuron space)",
                yaxis_title="Depth (neuron space)",
                zaxis_title="Layer",
                camera=dict(
                    eye=dict(x=1.5, y=1.5, z=1.2)
                ),
                aspectmode='auto'
            ),
            showlegend=True,
            height=900,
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

    def _add_constrained_layer0(self, fig: go.Figure, z: float,
                               neurons_per_layer: int, colors: dict):
        """
        Add Layer 0 with brainstem constraint visualization.

        Shows:
        - 256 center neurons (red, tight cluster at center)
        - Inactive surrounding neurons (gray, dimmed, wider spread)
        """
        n_head = self.config['n_head']
        neurons_per_head = neurons_per_layer // n_head  # 8,192

        # Center constraint positions
        center_start = (neurons_per_head - 256) // 2  # 3,968
        center_end = center_start + 256  # 4,224

        # Sample center neurons (active, constrained) - tight cluster
        n_center_sample = min(256, 100)
        phi_center = np.random.uniform(0, np.pi, n_center_sample)
        theta_center = np.random.uniform(0, 2*np.pi, n_center_sample)
        radius_center = 0.3  # Tight trunk

        x_center = radius_center * np.sin(phi_center) * np.cos(theta_center)
        y_center = radius_center * np.sin(phi_center) * np.sin(theta_center)
        z_center = np.full(n_center_sample, z)

        fig.add_trace(go.Scatter3d(
            x=x_center, y=y_center, z=z_center,
            mode='markers',
            marker=dict(
                size=5,
                color=colors['layer0_constrained'],
                opacity=0.9,
                symbol='diamond'
            ),
            name=f"L0 Active (256 center neurons)",
            text=[f"L0 Active<br>Center neuron {i}/{256}" for i in range(n_center_sample)],
            hoverinfo='text'
        ))

        # Sample inactive neurons (masked out) - wider spread, dimmed
        n_inactive = neurons_per_layer - 256
        n_inactive_sample = min(n_inactive, 150)
        phi_inactive = np.random.uniform(0, np.pi, n_inactive_sample)
        theta_inactive = np.random.uniform(0, 2*np.pi, n_inactive_sample)
        radius_inactive = np.random.uniform(0.8, 1.5, n_inactive_sample)  # Wider spread

        x_inactive = radius_inactive * np.sin(phi_inactive) * np.cos(theta_inactive)
        y_inactive = radius_inactive * np.sin(phi_inactive) * np.sin(theta_inactive)
        z_inactive = np.full(n_inactive_sample, z)

        fig.add_trace(go.Scatter3d(
            x=x_inactive, y=y_inactive, z=z_inactive,
            mode='markers',
            marker=dict(
                size=2,
                color=colors['layer0_inactive'],
                opacity=0.3
            ),
            name=f"L0 Inactive ({n_inactive:,} masked)",
            text=[f"L0 Inactive<br>Masked neuron" for _ in range(n_inactive_sample)],
            hoverinfo='text'
        ))

    def _add_spreading_layer(self, fig: go.Figure, z: float, neurons_per_layer: int,
                            color: str, name: str, spread_factor: float):
        """
        Add upper layer with progressive spreading.

        Args:
            spread_factor: Multiplier for radius (1.0 = base, 3.0 = full canopy)
        """
        # Sample neurons to visualize (max 100 for performance)
        n_sample = min(neurons_per_layer, 100)

        # Create sphere of neurons with spreading
        phi = np.random.uniform(0, np.pi, n_sample)
        theta = np.random.uniform(0, 2*np.pi, n_sample)

        # Base radius multiplied by spread factor
        base_radius = 1.0
        radius = base_radius * spread_factor

        x = radius * np.sin(phi) * np.cos(theta)
        y = radius * np.sin(phi) * np.sin(theta)
        z_pos = np.full(n_sample, z)

        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z_pos,
            mode='markers',
            marker=dict(
                size=3,
                color=color,
                opacity=0.6
            ),
            name=name,
            text=[f"{name}<br>Neuron {i}/{neurons_per_layer:,}" for i in range(n_sample)],
            hoverinfo='text'
        ))

    def _calculate_params(self) -> int:
        """Calculate total model parameters."""
        n_layer = self.config['n_layer']
        n_embd = self.config['n_embd']
        n_head = self.config['n_head']
        vocab_size = self.config['vocab_size']
        mlp_mult = self.config.get('mlp_internal_dim_multiplier', 4)

        # Embedding parameters
        params_emb = vocab_size * n_embd

        # Per-layer parameters
        # Encoder: n_head × n_embd × N
        N = (mlp_mult * n_embd) // n_head
        params_encoder = n_head * n_embd * N

        # Decoder: (n_head × N) × n_embd
        params_decoder = (n_head * N) * n_embd

        # Encoder_v: n_head × n_embd × N
        params_encoder_v = n_head * n_embd * N

        # Per-layer total
        params_per_layer = params_encoder + params_decoder + params_encoder_v

        # LM head: n_embd × vocab_size
        params_lm_head = n_embd * vocab_size

        # Total
        total_params = params_emb + (params_per_layer * n_layer) + params_lm_head

        return total_params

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
