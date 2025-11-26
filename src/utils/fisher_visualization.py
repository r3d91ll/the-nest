#!/usr/bin/env python3
"""
Fisher-Informed 3D Semantic Manifold Visualization

Visualizes BDH's parameter space using Fisher information distance to reveal
the underlying semantic manifold structure.

Key Concepts:
- Fisher information distance (not Euclidean) for semantic similarity
- High curvature regions = category boundaries
- Importance scores = parameter criticality
- Low-dimensional embedding of high-dimensional parameter space
"""

import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.manifold import MDS
from sklearn.neighbors import NearestNeighbors


def load_fisher_matrix(fisher_path: Path) -> Dict[str, torch.Tensor]:
    """
    Load Fisher information matrix from checkpoint.

    Args:
        fisher_path: Path to fisher.pt file

    Returns:
        Dictionary mapping parameter names to Fisher tensors
    """
    checkpoint = torch.load(fisher_path, map_location='cpu')

    # Fisher checkpoint contains 'fisher_information' dict
    if 'fisher_information' in checkpoint:
        return checkpoint['fisher_information']
    else:
        # Legacy format: direct dict
        return checkpoint


def extract_fisher_importance(
    fisher_dict: Dict[str, torch.Tensor],
    layer_idx: Optional[int] = None,
    top_k: Optional[int] = None
) -> Tuple[np.ndarray, List[np.ndarray], List[Dict[str, Any]]]:
    """
    Extract Fisher importance scores and parameter positions.

    Args:
        fisher_dict: Fisher information dictionary
        layer_idx: Optional layer filter (0-5 for BDH)
        top_k: Optional limit to top-k most important parameters

    Returns:
        importance_scores: Array of importance values (shape: n_params,)
        positions: List of parameter tensors (high-dimensional)
        metadata: List of parameter metadata dicts
    """
    importance_scores = []
    positions = []
    metadata = []

    for param_name, fisher_tensor in fisher_dict.items():
        # Filter by layer if specified
        if layer_idx is not None:
            if f'layers.{layer_idx}.' not in param_name and f'layer.{layer_idx}.' not in param_name:
                continue

        # Fisher importance = mean of diagonal (parameter importance)
        # For matrices: mean across all elements
        importance = fisher_tensor.abs().mean().item()

        # Flatten parameter for position
        position = fisher_tensor.flatten().cpu().numpy()

        # Extract metadata
        layer = extract_layer_index(param_name)
        head = extract_head_index(param_name)
        param_type = extract_param_type(param_name)

        importance_scores.append(importance)
        positions.append(position)
        metadata.append({
            'param': param_name,
            'layer': layer,
            'head': head,
            'type': param_type,
            'shape': tuple(fisher_tensor.shape),
            'numel': fisher_tensor.numel(),
        })

    # Convert to numpy
    importance_scores = np.array(importance_scores)

    # Sort by importance and take top-k if specified
    if top_k is not None and top_k < len(importance_scores):
        indices = np.argsort(importance_scores)[-top_k:]
        importance_scores = importance_scores[indices]
        positions = [positions[i] for i in indices]
        metadata = [metadata[i] for i in indices]

    return importance_scores, positions, metadata


def extract_layer_index(param_name: str) -> Optional[int]:
    """Extract layer index from parameter name."""
    if 'layers.' in param_name:
        parts = param_name.split('.')
        for i, part in enumerate(parts):
            if part == 'layers' and i + 1 < len(parts):
                try:
                    return int(parts[i + 1])
                except ValueError:
                    pass
    return None


def extract_head_index(param_name: str) -> Optional[int]:
    """Extract attention head index if applicable."""
    # BDH attention heads are implicit in the embedding dimension
    # This is a placeholder for future detailed analysis
    return None


def extract_param_type(param_name: str) -> str:
    """Extract parameter type (encoder, decoder, attention, etc.)."""
    if 'encoder' in param_name.lower():
        return 'encoder'
    elif 'decoder' in param_name.lower():
        return 'decoder'
    elif 'attn' in param_name.lower() or 'attention' in param_name.lower():
        return 'attention'
    elif 'mlp' in param_name.lower():
        return 'mlp'
    elif 'embed' in param_name.lower():
        return 'embedding'
    elif 'ln' in param_name.lower() or 'norm' in param_name.lower():
        return 'normalization'
    else:
        return 'other'


def compute_fisher_distances(
    positions: List[np.ndarray],
    importance_scores: np.ndarray,
    subsample: Optional[int] = None
) -> np.ndarray:
    """
    Compute pairwise Fisher information distances.

    Uses Fisher importance as a Riemannian metric weight.

    Args:
        positions: List of parameter position vectors
        importance_scores: Fisher importance for each parameter
        subsample: Optional subsampling for large parameter sets

    Returns:
        Distance matrix (n_params × n_params)
    """
    n_points = len(positions)

    # Subsample if needed (for computational efficiency)
    if subsample is not None and subsample < n_points:
        indices = np.random.choice(n_points, subsample, replace=False)
        positions = [positions[i] for i in indices]
        importance_scores = importance_scores[indices]
        n_points = subsample

    # Pad positions to same length (use max length)
    max_len = max(len(p) for p in positions)
    positions_padded = np.zeros((n_points, max_len))
    for i, pos in enumerate(positions):
        positions_padded[i, :len(pos)] = pos

    # Compute Fisher distance matrix
    fisher_distances = np.zeros((n_points, n_points))

    for i in range(n_points):
        for j in range(i + 1, n_points):
            # Difference vector
            diff = positions_padded[i] - positions_padded[j]

            # Weight by geometric mean of Fisher importance
            # This approximates Fisher metric: d_F^2 = (θ_i - θ_j)^T F (θ_i - θ_j)
            weight = np.sqrt(importance_scores[i] * importance_scores[j])

            # Fisher distance
            dist = np.linalg.norm(diff) * weight

            fisher_distances[i, j] = dist
            fisher_distances[j, i] = dist

    return fisher_distances


def project_to_3d(
    fisher_distances: np.ndarray,
    method: str = 'mds',
    random_state: int = 42
) -> np.ndarray:
    """
    Project Fisher distance matrix to 3D using dimensionality reduction.

    Args:
        fisher_distances: Pairwise distance matrix
        method: Projection method ('mds', 'tsne', 'umap')
        random_state: Random seed for reproducibility

    Returns:
        3D positions (n_points × 3)
    """
    if method == 'mds':
        # Metric MDS preserves distances
        mds = MDS(n_components=3, dissimilarity='precomputed', random_state=random_state)
        positions_3d = mds.fit_transform(fisher_distances)

    elif method == 'tsne':
        # t-SNE for local structure
        from sklearn.manifold import TSNE
        tsne = TSNE(n_components=3, metric='precomputed', random_state=random_state)
        positions_3d = tsne.fit_transform(fisher_distances)

    elif method == 'umap':
        # UMAP for both local and global structure
        try:
            import umap
            reducer = umap.UMAP(n_components=3, metric='precomputed', random_state=random_state)
            positions_3d = reducer.fit_transform(fisher_distances)
        except ImportError:
            print("UMAP not installed, falling back to MDS")
            mds = MDS(n_components=3, dissimilarity='precomputed', random_state=random_state)
            positions_3d = mds.fit_transform(fisher_distances)
    else:
        raise ValueError(f"Unknown method: {method}")

    return positions_3d


def estimate_manifold_curvature(
    positions_3d: np.ndarray,
    k_neighbors: int = 10
) -> np.ndarray:
    """
    Estimate local manifold curvature using k-nearest neighbors.

    High curvature indicates semantic category boundaries.

    Args:
        positions_3d: 3D positions (n_points × 3)
        k_neighbors: Number of neighbors for local estimation

    Returns:
        Curvature estimates (n_points,)
    """
    n_points = positions_3d.shape[0]
    k = min(k_neighbors, n_points - 1)

    nbrs = NearestNeighbors(n_neighbors=k + 1).fit(positions_3d)  # +1 to exclude self
    distances, indices = nbrs.kneighbors(positions_3d)

    curvatures = []
    for i in range(n_points):
        # Local neighborhood (excluding self)
        neighbors = positions_3d[indices[i, 1:]]  # Skip first (self)

        # Center neighborhood
        centered = neighbors - neighbors.mean(axis=0)

        # Covariance matrix
        cov = centered.T @ centered / len(neighbors)

        # Eigenvalues (principal components)
        eigenvalues = np.linalg.eigvalsh(cov)
        eigenvalues = np.sort(eigenvalues)[::-1]  # Descending

        # Curvature metric: 1 - (min_eigenvalue / max_eigenvalue)
        # High curvature when local neighborhood doesn't lie on a plane
        if eigenvalues[0] > 1e-8:  # Avoid division by zero
            curvature = 1.0 - (eigenvalues[-1] / eigenvalues[0])
        else:
            curvature = 0.0

        curvatures.append(curvature)

    return np.array(curvatures)


def create_fisher_3d_plot(
    positions_3d: np.ndarray,
    importance_scores: np.ndarray,
    curvatures: np.ndarray,
    metadata: List[Dict[str, Any]],
    title: str = "Fisher-Informed Semantic Manifold",
    color_scale: str = 'Viridis'
) -> go.Figure:
    """
    Create interactive 3D scatter plot of semantic manifold.

    Args:
        positions_3d: 3D coordinates (n_points × 3)
        importance_scores: Fisher importance values
        curvatures: Local curvature estimates
        metadata: Parameter metadata for hover text
        title: Plot title
        color_scale: Plotly color scale

    Returns:
        Plotly figure
    """
    # Normalize importance for color scale
    importance_norm = (importance_scores - importance_scores.min()) / (importance_scores.max() - importance_scores.min() + 1e-8)

    # Create hover text
    hover_text = []
    for i, meta in enumerate(metadata):
        text = (
            f"<b>{meta['param']}</b><br>"
            f"Layer: {meta['layer'] if meta['layer'] is not None else 'N/A'}<br>"
            f"Type: {meta['type']}<br>"
            f"Shape: {meta['shape']}<br>"
            f"Fisher Importance: {importance_scores[i]:.6f}<br>"
            f"Curvature: {curvatures[i]:.4f}"
        )
        hover_text.append(text)

    # Create 3D scatter
    fig = go.Figure(data=[
        go.Scatter3d(
            x=positions_3d[:, 0],
            y=positions_3d[:, 1],
            z=positions_3d[:, 2],
            mode='markers',
            marker=dict(
                size=6,
                color=importance_scores,  # Color by Fisher importance
                colorscale=color_scale,
                opacity=0.7,
                colorbar=dict(
                    title="Fisher<br>Importance",
                    thickness=20,
                    len=0.7,
                ),
                line=dict(
                    color=curvatures,  # Border color by curvature
                    width=1,
                    colorscale='Hot',
                )
            ),
            text=hover_text,
            hoverinfo='text',
            name='Parameters'
        )
    ])

    # Layout
    fig.update_layout(
        title=dict(
            text=title,
            font=dict(size=20)
        ),
        scene=dict(
            xaxis=dict(
                title='Fisher Dimension 1',
                backgroundcolor="rgb(20, 20, 20)",
                gridcolor="rgb(50, 50, 50)",
                showbackground=True,
            ),
            yaxis=dict(
                title='Fisher Dimension 2',
                backgroundcolor="rgb(20, 20, 20)",
                gridcolor="rgb(50, 50, 50)",
                showbackground=True,
            ),
            zaxis=dict(
                title='Fisher Dimension 3',
                backgroundcolor="rgb(20, 20, 20)",
                gridcolor="rgb(50, 50, 50)",
                showbackground=True,
            ),
            bgcolor='rgb(10, 10, 10)',
        ),
        paper_bgcolor='rgb(30, 30, 30)',
        font=dict(color='white'),
        height=800,
        margin=dict(l=0, r=0, t=50, b=0),
    )

    return fig


def create_comparison_plot(
    positions_3d_1: np.ndarray,
    positions_3d_2: np.ndarray,
    importance_1: np.ndarray,
    importance_2: np.ndarray,
    metadata_1: List[Dict],
    metadata_2: List[Dict],
    label_1: str = "Phase 1",
    label_2: str = "Phase 2"
) -> go.Figure:
    """
    Create overlay comparison of two Fisher manifolds (e.g., Phase 1 vs Phase 2).

    Args:
        positions_3d_1: Phase 1 3D positions
        positions_3d_2: Phase 2 3D positions
        importance_1: Phase 1 importance scores
        importance_2: Phase 2 importance scores
        metadata_1: Phase 1 metadata
        metadata_2: Phase 2 metadata
        label_1: Label for first manifold
        label_2: Label for second manifold

    Returns:
        Plotly figure with overlaid manifolds
    """
    # Create hover text for both phases
    hover_1 = [f"<b>{label_1}</b><br>{m['param']}<br>Importance: {imp:.6f}"
               for m, imp in zip(metadata_1, importance_1)]
    hover_2 = [f"<b>{label_2}</b><br>{m['param']}<br>Importance: {imp:.6f}"
               for m, imp in zip(metadata_2, importance_2)]

    fig = go.Figure()

    # Phase 1
    fig.add_trace(go.Scatter3d(
        x=positions_3d_1[:, 0],
        y=positions_3d_1[:, 1],
        z=positions_3d_1[:, 2],
        mode='markers',
        marker=dict(
            size=5,
            color=importance_1,
            colorscale='Blues',
            opacity=0.6,
            showscale=False,
        ),
        text=hover_1,
        hoverinfo='text',
        name=label_1
    ))

    # Phase 2
    fig.add_trace(go.Scatter3d(
        x=positions_3d_2[:, 0],
        y=positions_3d_2[:, 1],
        z=positions_3d_2[:, 2],
        mode='markers',
        marker=dict(
            size=5,
            color=importance_2,
            colorscale='Reds',
            opacity=0.6,
            showscale=False,
        ),
        text=hover_2,
        hoverinfo='text',
        name=label_2
    ))

    # Layout
    fig.update_layout(
        title=f"Fisher Manifold Comparison: {label_1} vs {label_2}",
        scene=dict(
            xaxis_title='Fisher Dimension 1',
            yaxis_title='Fisher Dimension 2',
            zaxis_title='Fisher Dimension 3',
            bgcolor='rgb(10, 10, 10)',
        ),
        paper_bgcolor='rgb(30, 30, 30)',
        font=dict(color='white'),
        height=800,
        showlegend=True,
    )

    return fig


def generate_fisher_visualization(
    fisher_path: Path,
    layer_idx: Optional[int] = None,
    top_k: int = 500,
    method: str = 'mds',
    k_neighbors: int = 10
) -> Tuple[go.Figure, Dict[str, Any]]:
    """
    Main function to generate Fisher-informed 3D visualization.

    Args:
        fisher_path: Path to Fisher matrix file
        layer_idx: Optional layer filter
        top_k: Number of top parameters to visualize
        method: Dimensionality reduction method
        k_neighbors: Neighbors for curvature estimation

    Returns:
        (figure, stats_dict)
    """
    # Load Fisher matrix
    fisher_dict = load_fisher_matrix(fisher_path)

    # Extract importance and positions
    importance, positions, metadata = extract_fisher_importance(
        fisher_dict, layer_idx=layer_idx, top_k=top_k
    )

    # Compute Fisher distances
    fisher_distances = compute_fisher_distances(positions, importance)

    # Project to 3D
    positions_3d = project_to_3d(fisher_distances, method=method)

    # Estimate curvature
    curvatures = estimate_manifold_curvature(positions_3d, k_neighbors=k_neighbors)

    # Create plot
    title = f"Fisher-Informed Semantic Manifold"
    if layer_idx is not None:
        title += f" (Layer {layer_idx})"

    fig = create_fisher_3d_plot(
        positions_3d, importance, curvatures, metadata, title=title
    )

    # Compute statistics
    stats = {
        'n_parameters': len(importance),
        'mean_importance': float(importance.mean()),
        'std_importance': float(importance.std()),
        'max_importance': float(importance.max()),
        'mean_curvature': float(curvatures.mean()),
        'max_curvature': float(curvatures.max()),
        'top_parameters': [metadata[i]['param'] for i in np.argsort(importance)[-10:][::-1]],
    }

    return fig, stats
