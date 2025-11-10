"""
Iteration Visualization Component

Component for visualizing iteration-by-iteration model activations and dynamics.

IMPORTANT: BDH uses shared parameters applied iteratively, NOT separate layer parameters.
- "Iteration 0" = First pass through shared encoder/decoder
- "Iteration 11" = Twelfth pass through SAME encoder/decoder
- Specialization emerges from residual accumulation, not parameter differences

See: TRANSFORMER_VS_BDH.md for architectural details
"""

from pathlib import Path
from typing import Dict, List, Optional

import plotly.graph_objects as go
from plotly.subplots import make_subplots


def create_iteration_visualization(iteration_data: Optional[Dict] = None) -> go.Figure:
    """
    Create iteration-by-iteration visualization.

    Args:
        iteration_data: Dictionary containing per-iteration metrics

    Returns:
        Plotly figure with iteration visualizations
    """
    if not iteration_data:
        return go.Figure().add_annotation(
            text="Iteration visualization data not available",
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color='gray')
        )

    # TODO: Implement based on actual iteration data format
    # This will depend on what metrics are logged during training

    # Placeholder implementation
    fig = go.Figure()
    fig.add_annotation(
        text="Iteration visualization coming soon",
        xref="paper", yref="paper",
        x=0.5, y=0.5, showarrow=False,
        font=dict(size=16, color='gray')
    )

    return fig


def create_activation_heatmap(activations: List[List[float]], iteration_names: Optional[List[str]] = None) -> go.Figure:
    """
    Create heatmap of iteration activations.

    Args:
        activations: 2D array of activation values [iterations x neurons]
        iteration_names: Optional names for each iteration (e.g., "Iteration 0", "Iteration 6")

    Returns:
        Plotly heatmap figure
    """
    if not activations:
        return go.Figure()

    if iteration_names is None:
        iteration_names = [f"Iteration {i}" for i in range(len(activations))]

    fig = go.Figure(data=go.Heatmap(
        z=activations,
        y=iteration_names,
        colorscale='Viridis',
        colorbar=dict(title="Activation")
    ))

    fig.update_layout(
        title="Iteration Activations (Same Encoder Applied Repeatedly)",
        xaxis_title="Neuron Index",
        yaxis_title="Iteration (Pass Through Shared Encoder)",
        template="plotly_white",
        height=600
    )

    return fig


def create_weight_distribution(weights_by_iteration: Dict[str, List[float]]) -> go.Figure:
    """
    Create weight distribution visualization.

    NOTE: In BDH, weights are SHARED across all iterations.
    This function shows how the SAME weights produce different outputs
    at different iteration depths due to residual accumulation.

    Args:
        weights_by_iteration: Dictionary mapping iteration names to effective weight usage

    Returns:
        Plotly figure with weight distributions
    """
    if not weights_by_iteration:
        return go.Figure()

    fig = go.Figure()

    for iteration_name, weights in weights_by_iteration.items():
        fig.add_trace(go.Violin(
            y=weights,
            name=iteration_name,
            box_visible=True,
            meanline_visible=True
        ))

    fig.update_layout(
        title="Effective Weight Usage by Iteration (Shared Parameters)",
        yaxis_title="Weight Value",
        template="plotly_white",
        height=500
    )

    return fig


def create_gradient_flow(gradients_by_iteration: Dict[str, List[float]]) -> go.Figure:
    """
    Create gradient flow visualization.

    Shows how gradients flow through iterations. Since parameters are shared,
    gradients accumulate across all iterations.

    Args:
        gradients_by_iteration: Dictionary mapping iteration names to gradient magnitudes

    Returns:
        Plotly figure showing gradient flow
    """
    if not gradients_by_iteration:
        return go.Figure()

    iteration_names = list(gradients_by_iteration.keys())
    avg_gradients = [sum(grads) / len(grads) if grads else 0 for grads in gradients_by_iteration.values()]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=iteration_names,
        y=avg_gradients,
        marker_color='#3498db'
    ))

    fig.update_layout(
        title="Gradient Flow Across Iterations (Shared Parameter Updates)",
        xaxis_title="Iteration (Pass Through Encoder)",
        yaxis_title="Average Gradient Magnitude",
        template="plotly_white",
        height=400
    )

    return fig
