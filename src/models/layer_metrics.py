"""
Layer-wise Activation Metrics for BDH Models

Provides modularized functions for computing layer activation statistics
that work with torch.compile (by computing outside the forward pass).

This module addresses the critical issue where torch.compile excludes
side-effect code (like self.layer0_stats = ...) from the optimized graph.

Usage:
    from src.models.layer_metrics import compute_layer0_stats_manual

    # In training loop
    layer0_stats = compute_layer0_stats_manual(model, input_ids, config)

    # Returns dict with:
    # - active_neurons: Count of active neurons
    # - utilization: Percentage utilization
    # - sparsity: Fraction of inactive neurons
    # - mean_activation: Mean activation value
    # - max_activation: Max activation value
    # - top_k_threshold: Minimum value in top-k (if constrained)
"""

import torch
import torch.nn.functional as F
from typing import Dict, Optional


def compute_layer0_stats_manual(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    config
) -> Dict[str, float]:
    """
    Manually compute Layer 0 statistics (works with torch.compile).

    This function replicates the Layer 0 forward pass outside of the
    compiled model to compute activation statistics. It handles both
    constrained (top-k) and unconstrained cases.

    Args:
        model: BDH model (may be compiled with torch.compile)
        input_ids: Input tensor (B, T)
        config: BDHConfig with model architecture details

    Returns:
        Dict with Layer 0 statistics:
            - active_neurons: Total count of active neurons
            - utilization: Percentage of neurons used
            - sparsity: Fraction of neurons inactive
            - mean_activation: Mean activation magnitude
            - max_activation: Maximum activation value
            - top_k_threshold: Minimum value in top-k (0.0 if unconstrained)

    Note:
        - For constrained models: Uses global top-k selection
        - For unconstrained: Counts all neurons above threshold (0.0)
        - Works with torch.compile by avoiding side-effect code
    """
    # Import constraint functions (may be in experiment code or centralized)
    try:
        from topk_constraint import apply_topk_constraint, compute_topk_stats, compute_unconstrained_stats
    except ImportError:
        # Fallback: try experiment-local import
        import sys
        from pathlib import Path
        # This should be called from training script, so topk_constraint should be available
        raise ImportError(
            "Could not import topk_constraint functions. "
            "Ensure topk_constraint.py is in the Python path."
        )

    # Get original model if compiled
    orig_model = model._orig_mod if hasattr(model, '_orig_mod') else model

    with torch.no_grad():
        # Replicate Layer 0 forward pass
        x = orig_model.embed(input_ids).unsqueeze(1)  # B, 1, T, D
        x = orig_model.ln(x)

        # Layer 0 encoder
        x_latent = x @ orig_model.encoder  # B, nh, T, N
        x_sparse = F.relu(x_latent)

        # Compute stats based on whether constraint is active
        if hasattr(config, 'layer0_topk') and config.layer0_topk is not None:
            # CONSTRAINED: Apply constraint and compute stats
            x_sparse_original = x_sparse.clone()
            x_constrained = apply_topk_constraint(x_sparse, k=config.layer0_topk, global_topk=True)
            stats = compute_topk_stats(x_sparse_original, x_constrained, k=config.layer0_topk)
        else:
            # UNCONSTRAINED: Compute unconstrained stats
            stats = compute_unconstrained_stats(x_sparse)

    return stats


def compute_all_layer_stats_manual(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    config,
    layers_to_track: Optional[list] = None
) -> Dict[str, float]:
    """
    Compute activation statistics for multiple layers.

    This is a future expansion that will enable tracking all layers
    simultaneously. Currently focuses on Layer 0.

    Args:
        model: BDH model
        input_ids: Input tensor (B, T)
        config: BDHConfig
        layers_to_track: List of layer indices to track (default: [0])

    Returns:
        Dict with keys like 'layer_0_active_neurons', 'layer_1_active_neurons', etc.

    Example:
        stats = compute_all_layer_stats_manual(model, x, config, layers_to_track=[0, 1, 2])
        # Returns:
        {
            'layer_0_active_neurons': 21760,
            'layer_0_sparsity': 0.9994,
            'layer_1_active_neurons': 50000,
            'layer_1_sparsity': 0.9965,
            ...
        }
    """
    if layers_to_track is None:
        layers_to_track = [0]  # Default: only Layer 0

    # Get original model if compiled
    orig_model = model._orig_mod if hasattr(model, '_orig_mod') else model

    all_stats = {}

    with torch.no_grad():
        # Replicate forward pass layer by layer
        x = orig_model.embed(input_ids).unsqueeze(1)  # B, 1, T, D
        x = orig_model.ln(x)

        for level in range(config.n_layer):
            # Encoder (sparse key/query space)
            x_latent = x @ orig_model.encoder  # B, nh, T, N
            x_sparse = F.relu(x_latent)

            # If this layer is being tracked, compute stats
            if level in layers_to_track:
                # Check for layer-specific constraint
                constraint_attr = f'layer{level}_topk'
                constraint_k = getattr(config, constraint_attr, None) if hasattr(config, constraint_attr) else None

                # Import constraint functions
                try:
                    from topk_constraint import apply_topk_constraint, compute_topk_stats, compute_unconstrained_stats
                except ImportError:
                    # Skip stats if functions not available
                    continue

                if constraint_k is not None:
                    # Constrained
                    x_sparse_original = x_sparse.clone()
                    x_constrained = apply_topk_constraint(x_sparse, k=constraint_k, global_topk=True)
                    layer_stats = compute_topk_stats(x_sparse_original, x_constrained, k=constraint_k)
                else:
                    # Unconstrained
                    layer_stats = compute_unconstrained_stats(x_sparse)

                # Add to dict with layer prefix
                for key, value in layer_stats.items():
                    all_stats[f'layer_{level}_{key}'] = value

            # Continue forward pass (for next layer)
            yKV = orig_model.attn(Q=x_sparse, K=x_sparse, V=x)
            yKV = orig_model.ln(yKV)

            y_latent = yKV @ orig_model.encoder_v
            y_sparse = F.relu(y_latent)

            xy_sparse = x_sparse * y_sparse  # Hebbian product
            xy_sparse = orig_model.drop(xy_sparse)

            B, nh, T, N = xy_sparse.shape
            yMLP = (
                xy_sparse.transpose(1, 2).reshape(B, 1, T, N * nh)
                @ orig_model.decoder
            )
            y = orig_model.ln(yMLP)
            x = orig_model.ln(x + y)  # Residual

    return all_stats


# Backward compatibility alias
compute_layer0_stats = compute_layer0_stats_manual


__all__ = [
    'compute_layer0_stats_manual',
    'compute_all_layer_stats_manual',
    'compute_layer0_stats',  # Alias
]
