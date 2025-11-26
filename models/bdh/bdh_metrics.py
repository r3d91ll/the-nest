#!/usr/bin/env python3
"""
BDH-Specific Metrics Collection

Tracks architecture-specific measurements during training:
1. Hebbian Synapse Sparsity (target: 4-5%)
2. D_eff (Effective Dimensionality via PCA)
3. β (Dimensional Collapse Indicator)
4. Layer Activation Patterns (task-layer specialization)
5. Dominant Neuron Identification
6. Foundation Layer Analysis
7. Primitive Locking Validation (Phase 2)
8. Catastrophic Forgetting Tests (Phase 3+)

Logs to JSON Lines format for easy parsing and dashboard integration.
"""

import json
import time
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

import torch
import numpy as np
from sklearn.decomposition import PCA


class BDHMetricsLogger:
    """
    Logger for BDH architecture-specific metrics.

    Writes to JSON Lines format for easy parsing and integration with dashboard.
    """

    def __init__(self, log_dir: Path, experiment_name: str = "bdh_1b"):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.experiment_name = experiment_name
        self.metrics_file = self.log_dir / "bdh_metrics.jsonl"

        # Open file for appending
        self.file = open(self.metrics_file, 'a', encoding='utf-8')

        print(f"BDH Metrics logging to: {self.metrics_file}")

    def log_metric(self, metric_dict: Dict[str, Any]):
        """Write a single metric entry to log file."""
        metric_dict['timestamp'] = time.time()
        metric_dict['experiment'] = self.experiment_name

        json.dump(metric_dict, self.file)
        self.file.write('\n')
        self.file.flush()  # Ensure written immediately

    def close(self):
        """Close log file."""
        self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


def compute_hebbian_sparsity(xy_sparse: torch.Tensor) -> float:
    """
    Compute Hebbian synapse sparsity.

    Target: 4-5% (paper specification)

    Args:
        xy_sparse: Hebbian co-activation tensor (B, n_layers, n_heads, seq_len, dim)

    Returns:
        Sparsity percentage (0-100)
    """
    non_zero = (xy_sparse != 0).float().mean().item()
    return non_zero * 100.0


def compute_deff_and_beta(embeddings: torch.Tensor,
                          variance_threshold: float = 0.95) -> Tuple[int, float, float]:
    """
    Compute D_eff (effective dimensionality) and β (collapse indicator) via PCA.

    Targets:
        - D_eff ratio: >8% (>20 dims for 256-dim embeddings)
        - β: <2.0 (lower is better)

    Args:
        embeddings: (n_samples, embedding_dim) tensor
        variance_threshold: Variance threshold for D_eff calculation

    Returns:
        (D_eff, D_eff_ratio, β)
    """
    # Convert to numpy
    if isinstance(embeddings, torch.Tensor):
        embeddings = embeddings.detach().cpu().numpy()

    n_samples, embedding_dim = embeddings.shape

    # Ensure we have enough samples
    if n_samples < 10:
        return 0, 0.0, 0.0

    # Fit PCA
    n_components = min(n_samples, embedding_dim)
    pca = PCA(n_components=n_components)
    pca.fit(embeddings)

    # Compute D_eff (number of dimensions for X% variance)
    explained_variance = pca.explained_variance_ratio_
    cumsum_variance = np.cumsum(explained_variance)
    D_eff = int(np.sum(cumsum_variance < variance_threshold) + 1)
    D_eff_ratio = D_eff / embedding_dim

    # Compute β (dimensional collapse indicator)
    # β measures rate of eigenvalue decay
    # Lower β = slower decay = better preservation
    eigenvalues = pca.explained_variance_

    # Compute β via ratio of top eigenvalues
    # β = λ_max / λ_min (of top 10% of eigenvalues)
    top_k = max(2, int(0.1 * len(eigenvalues)))
    top_eigenvalues = eigenvalues[:top_k]

    if len(top_eigenvalues) > 1 and top_eigenvalues[-1] > 1e-10:
        beta = top_eigenvalues[0] / top_eigenvalues[-1]
        # Normalize to log scale for interpretability
        beta = np.log10(beta)
    else:
        beta = 0.0

    return D_eff, D_eff_ratio, beta


def compute_layer_activation_patterns(xy_sparse: torch.Tensor) -> Dict[str, Any]:
    """
    Compute layer-wise activation patterns.

    Identifies which layers show peak activation (task-layer specialization).

    Args:
        xy_sparse: (B, n_layers, n_heads, seq_len, dim)

    Returns:
        Dictionary with layer statistics
    """
    # Compute max activation per layer
    # Shape: (B, n_layers)
    max_per_layer = xy_sparse.abs().amax(dim=(-1, -2, -3))  # Max over heads, seq, dim

    # Average across batch
    layer_activations = max_per_layer.mean(dim=0).cpu().numpy()  # (n_layers,)

    # Find dominant layer
    dominant_layer = int(layer_activations.argmax())
    dominant_value = float(layer_activations[dominant_layer])

    # Compute activation distribution
    total_activation = layer_activations.sum()
    layer_percentages = (layer_activations / total_activation * 100).tolist()

    return {
        'layer_activations': layer_activations.tolist(),
        'layer_percentages': layer_percentages,
        'dominant_layer': dominant_layer,
        'dominant_value': dominant_value,
        'activation_spread': float(layer_activations.std()),
    }


def find_dominant_neurons(xy_sparse: torch.Tensor,
                         threshold_percentile: float = 99.9,
                         top_k: int = 10) -> List[Dict[str, Any]]:
    """
    Identify dominant neurons (most frequently strongly activated).

    Args:
        xy_sparse: (B, n_layers, n_heads, seq_len, dim)
        threshold_percentile: Percentile for "strong" activation
        top_k: Number of top neurons to return

    Returns:
        List of dominant neuron dictionaries
    """
    # Flatten all activations to find threshold
    all_activations = xy_sparse.abs().flatten()
    strong_threshold = torch.quantile(all_activations, threshold_percentile / 100.0)

    # Find activations above threshold
    strong_mask = xy_sparse.abs() > strong_threshold

    # Count activations per neuron position (layer, head, neuron)
    B, n_layers, n_heads, seq_len, dim = xy_sparse.shape

    neuron_counts = {}

    # This is expensive for large tensors, so sample if needed
    if B * seq_len > 1000:
        # Sample 1000 positions
        sample_indices = torch.randperm(B * seq_len)[:1000]
        strong_mask = strong_mask.reshape(B * seq_len, n_layers, n_heads, dim)
        strong_mask = strong_mask[sample_indices]
        strong_mask = strong_mask.reshape(-1, n_layers, n_heads, dim)

    # Count per (layer, head, neuron)
    for layer in range(n_layers):
        for head in range(n_heads):
            for neuron in range(dim):
                count = strong_mask[:, layer, head, :, neuron].sum().item()
                if count > 0:
                    neuron_counts[(layer, head, neuron)] = count

    # Sort by count
    sorted_neurons = sorted(neuron_counts.items(), key=lambda x: x[1], reverse=True)

    # Return top K
    dominant = []
    total_activations = sum(neuron_counts.values())

    for (layer, head, neuron), count in sorted_neurons[:top_k]:
        percentage = (count / total_activations * 100) if total_activations > 0 else 0
        dominant.append({
            'layer': layer,
            'head': head,
            'neuron': neuron,
            'count': int(count),
            'percentage': float(percentage),
        })

    return dominant


def compute_foundation_layer_strength(xy_sparse: torch.Tensor,
                                     dominant_layer: int) -> Dict[str, float]:
    """
    Analyze foundation layers (layers below dominant layer).

    Principle: Complex tasks need deeper foundations.

    Args:
        xy_sparse: (B, n_layers, n_heads, seq_len, dim)
        dominant_layer: Index of peak activation layer

    Returns:
        Dictionary with foundation analysis
    """
    if dominant_layer == 0:
        return {
            'foundation_strength': 0.0,
            'foundation_to_peak_ratio': 0.0,
            'n_foundation_layers': 0,
        }

    # Foundation layers: 0 to dominant_layer-1
    foundation_layers = list(range(dominant_layer))

    # Compute average activation in foundation vs peak
    foundation_activations = xy_sparse[:, foundation_layers, :, :, :].abs().mean().item()
    peak_activation = xy_sparse[:, dominant_layer, :, :, :].abs().mean().item()

    ratio = foundation_activations / peak_activation if peak_activation > 0 else 0.0

    return {
        'foundation_strength': float(foundation_activations),
        'peak_strength': float(peak_activation),
        'foundation_to_peak_ratio': float(ratio),
        'n_foundation_layers': len(foundation_layers),
    }


def compute_primitive_locking_metrics(model: torch.nn.Module,
                                     layer_idx: int = 0) -> Dict[str, float]:
    """
    Measure primitive locking in Layer 0.

    After sufficient training, Layer 0 should show:
    - Low variance (same neurons activate consistently)
    - Hebbian weight stability (weights plateau)

    Args:
        model: BDH model
        layer_idx: Which layer to analyze (default: 0)

    Returns:
        Dictionary with locking metrics
    """
    # This requires access to internal state during forward pass
    # For now, return placeholder
    # TODO: Implement via hooks or model instrumentation

    return {
        'layer_idx': layer_idx,
        'activation_variance': 0.0,  # Placeholder
        'weight_drift': 0.0,  # Placeholder
        'locked': False,  # Placeholder
    }


def log_bdh_metrics(logger: BDHMetricsLogger,
                   iteration: int,
                   phase: int,
                   xy_sparse: torch.Tensor,
                   embeddings: Optional[torch.Tensor] = None,
                   loss: Optional[float] = None):
    """
    Compute and log all BDH metrics for current iteration.

    Args:
        logger: BDHMetricsLogger instance
        iteration: Current training iteration
        phase: Current training phase (2, 3, 4, 5)
        xy_sparse: Hebbian co-activation tensor
        embeddings: Optional embeddings for PCA analysis
        loss: Optional training loss
    """
    metrics = {
        'iteration': iteration,
        'phase': phase,
        'metric_type': 'bdh_architecture',
    }

    if loss is not None:
        metrics['loss'] = float(loss)

    # 1. Hebbian Sparsity (target: 4-5%)
    hebbian_sparsity = compute_hebbian_sparsity(xy_sparse)
    metrics['hebbian_sparsity_pct'] = float(hebbian_sparsity)

    # 2. Layer Activation Patterns
    layer_patterns = compute_layer_activation_patterns(xy_sparse)
    metrics.update({
        f'layer_{i}_activation': float(act)
        for i, act in enumerate(layer_patterns['layer_activations'])
    })
    metrics['dominant_layer'] = layer_patterns['dominant_layer']
    metrics['dominant_value'] = layer_patterns['dominant_value']
    metrics['activation_spread'] = layer_patterns['activation_spread']

    # 3. D_eff and β (if embeddings provided)
    if embeddings is not None:
        D_eff, D_eff_ratio, beta = compute_deff_and_beta(embeddings)
        metrics['D_eff'] = int(D_eff)
        metrics['D_eff_ratio'] = float(D_eff_ratio)
        metrics['beta_collapse'] = float(beta)

    # 4. Dominant Neurons (top 5)
    dominant_neurons = find_dominant_neurons(xy_sparse, top_k=5)
    metrics['dominant_neurons'] = dominant_neurons

    # 5. Foundation Layer Analysis
    foundation = compute_foundation_layer_strength(xy_sparse, layer_patterns['dominant_layer'])
    metrics['foundation_strength'] = foundation['foundation_strength']
    metrics['foundation_to_peak_ratio'] = foundation['foundation_to_peak_ratio']

    # Log to file
    logger.log_metric(metrics)

    return metrics


# Example usage in training loop:
"""
from bdh_metrics import BDHMetricsLogger, log_bdh_metrics

# Initialize logger
metrics_logger = BDHMetricsLogger(
    log_dir=OUTPUT_DIR,
    experiment_name="bdh_1b_phase2"
)

# During training loop
for iteration in range(max_iters):
    # ... training code ...

    # Every N iterations, log BDH metrics
    if iteration % 100 == 0:
        with torch.no_grad():
            # Get Hebbian activations from model
            xy_sparse = model.get_hebbian_activations(inputs)

            # Optional: Get embeddings for PCA
            embeddings = model.embed(inputs)

            # Log metrics
            log_bdh_metrics(
                logger=metrics_logger,
                iteration=iteration,
                phase=current_phase,
                xy_sparse=xy_sparse,
                embeddings=embeddings,
                loss=loss.item()
            )

# Close logger when done
metrics_logger.close()
"""
