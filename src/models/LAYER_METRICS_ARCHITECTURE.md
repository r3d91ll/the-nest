# Layer-Wise Metrics Architecture

## Problem Statement

**Current Issue**: Layer 0 metrics were logging as 0 because `torch.compile()` excludes side-effect code (like `self.layer0_stats = ...`) from the optimized computation graph.

**Solution Discovered**: Compute metrics **outside** the compiled forward pass using a separate function that replicates the layer computation with `torch.no_grad()`.

## Critical Insight: torch.compile and Side Effects

**What Happened**:
```python
# INSIDE forward() - EXCLUDED by torch.compile
if level == 0:
    if self.training:
        self.layer0_stats = compute_topk_stats(...)  # ❌ Never runs!
```

**Why It Failed**:
- `torch.compile()` creates an optimized computation graph
- Side effects (assignments to `self.*`) are removed during optimization
- Stats were never computed, `self.layer0_stats` remained empty `{}`

**Working Solution**:
```python
# OUTSIDE forward() - Called during logging
def compute_layer0_stats_manual(model, input_ids, config):
    """Manually replicate Layer 0 forward pass and compute stats."""
    orig_model = model._orig_mod if hasattr(model, '_orig_mod') else model

    with torch.no_grad():
        # Replicate layer computation
        x = orig_model.embed(input_ids).unsqueeze(1)
        x = orig_model.ln(x)
        x_latent = x @ orig_model.encoder
        x_sparse = F.relu(x_latent)

        # Compute stats
        if config.layer0_topk is not None:
            stats = compute_topk_stats(x_sparse_original, x_constrained, k=config.layer0_topk)
        else:
            stats = compute_unconstrained_stats(x_sparse)

    return stats

# In training loop (iteration % log_interval == 0)
layer0_stats = compute_layer0_stats_manual(model, x, config)
```

## Proposed Architecture: Modular Layer Metrics

### Design Principles

1. **Separation of Concerns**: Metrics computation separate from training orchestration
2. **Layer-Agnostic**: Works for ANY layer (0 through n_layer-1)
3. **torch.compile Compatible**: All metrics computed outside compiled graph
4. **Minimal Overhead**: Only compute when logging (not every iteration)
5. **Extensible**: Easy to add new metrics per layer

### Module Structure

```
src/models/
├── bdh_metrics.py              # Existing BDH-wide metrics (Hebbian, D_eff, β)
├── layer_metrics.py            # NEW: Per-layer activation metrics
└── LAYER_METRICS_ARCHITECTURE.md  # This file
```

### Proposed API: `layer_metrics.py`

```python
"""
Layer-wise activation metrics for BDH models.

Computes statistics for each layer independently:
- Active neuron counts
- Sparsity patterns
- Activation magnitudes
- Top-k constraint effectiveness (if applied)
- Neuron utilization over time

Works with torch.compile by computing metrics OUTSIDE the forward pass.
"""

import torch
import torch.nn.functional as F
from typing import Dict, Optional, List
from dataclasses import dataclass


@dataclass
class LayerMetricsConfig:
    """Configuration for layer metrics collection."""
    n_layers: int                    # Total number of layers
    layers_to_track: Optional[List[int]] = None  # None = track all
    compute_per_timestep: bool = False  # Aggregate or per-timestep stats
    activation_threshold: float = 0.0   # Threshold for "active" neurons


class LayerMetricsCollector:
    """
    Collects activation metrics for each layer in a BDH model.

    Usage:
        collector = LayerMetricsCollector(config)

        # During training (every N iterations)
        metrics = collector.compute_all_layers(model, input_ids, model_config)

        # Returns:
        {
            'layer_0_active_neurons': 21760,
            'layer_0_sparsity': 0.9994,
            'layer_0_mean_activation': 2.48,
            'layer_0_max_activation': 4.67,
            'layer_1_active_neurons': 45000,
            'layer_1_sparsity': 0.9965,
            ...
        }
    """

    def __init__(self, config: LayerMetricsConfig):
        self.config = config
        self.layers_to_track = config.layers_to_track or list(range(config.n_layers))

    def compute_all_layers(
        self,
        model: torch.nn.Module,
        input_ids: torch.Tensor,
        model_config
    ) -> Dict[str, float]:
        """
        Compute metrics for all tracked layers.

        Args:
            model: BDH model (may be compiled)
            input_ids: Input tensor (B, T)
            model_config: BDHConfig with architecture details

        Returns:
            Dict with keys like 'layer_0_active_neurons', 'layer_1_sparsity', etc.
        """
        # Get original model if compiled
        orig_model = model._orig_mod if hasattr(model, '_orig_mod') else model

        metrics = {}

        with torch.no_grad():
            # Replicate forward pass layer by layer
            x = orig_model.embed(input_ids).unsqueeze(1)  # B, 1, T, D
            x = orig_model.ln(x)

            for level in self.layers_to_track:
                # Encoder (sparse key/query space)
                x_latent = x @ orig_model.encoder  # B, nh, T, N
                x_sparse = F.relu(x_latent)

                # Apply constraint if configured for this layer
                constraint_k = self._get_layer_constraint(level, model_config)
                if constraint_k is not None:
                    x_sparse = self._apply_constraint(x_sparse, constraint_k)

                # Compute layer statistics
                layer_stats = self._compute_layer_stats(
                    x_sparse,
                    layer_idx=level,
                    constraint_k=constraint_k
                )

                # Add to metrics dict
                for key, value in layer_stats.items():
                    metrics[f'layer_{level}_{key}'] = value

                # Continue forward pass (attention + decoder)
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

        return metrics

    def compute_single_layer(
        self,
        model: torch.nn.Module,
        input_ids: torch.Tensor,
        layer_idx: int,
        model_config
    ) -> Dict[str, float]:
        """
        Compute metrics for a single layer (more efficient if only tracking one).
        """
        # Similar to compute_all_layers but early-exit after target layer
        pass

    def _get_layer_constraint(self, layer_idx: int, model_config) -> Optional[int]:
        """Get top-k constraint for a specific layer (if configured)."""
        # Check for layer-specific constraint (e.g., layer0_topk, layer1_topk)
        constraint_attr = f'layer{layer_idx}_topk'
        if hasattr(model_config, constraint_attr):
            return getattr(model_config, constraint_attr)
        return None

    def _apply_constraint(self, x_sparse: torch.Tensor, k: int) -> torch.Tensor:
        """Apply top-k constraint (global across heads)."""
        from topk_constraint import apply_topk_constraint
        return apply_topk_constraint(x_sparse, k=k, global_topk=True)

    def _compute_layer_stats(
        self,
        x_sparse: torch.Tensor,
        layer_idx: int,
        constraint_k: Optional[int] = None
    ) -> Dict[str, float]:
        """
        Compute statistics for a single layer's activations.

        Args:
            x_sparse: (B, nh, T, N) - Layer activations
            layer_idx: Layer index
            constraint_k: Top-k value if constrained

        Returns:
            Dict with keys: 'active_neurons', 'sparsity', 'mean_activation', 'max_activation',
                           'utilization' (if constrained), 'top_k_threshold' (if constrained)
        """
        B, nh, T, N = x_sparse.shape
        total_neurons = B * nh * T * N

        # Count active neurons (above threshold)
        active_mask = (x_sparse > self.config.activation_threshold).float()
        active_neurons = active_mask.sum().item()

        # Sparsity: fraction of neurons at/below threshold
        sparsity = 1.0 - (active_neurons / total_neurons) if total_neurons > 0 else 0.0

        # Activation statistics
        positive_values = x_sparse[x_sparse > self.config.activation_threshold]
        mean_activation = positive_values.mean().item() if len(positive_values) > 0 else 0.0
        max_activation = x_sparse.max().item()

        stats = {
            'active_neurons': int(active_neurons),
            'sparsity': sparsity,
            'mean_activation': mean_activation,
            'max_activation': max_activation,
        }

        # If constrained, add utilization and threshold
        if constraint_k is not None:
            max_possible = B * T * constraint_k  # Maximum possible active (k per timestep)
            utilization = (active_neurons / max_possible) * 100 if max_possible > 0 else 0
            top_k_threshold = positive_values.min().item() if len(positive_values) > 0 else 0.0

            stats['utilization'] = utilization
            stats['top_k_threshold'] = top_k_threshold
        else:
            stats['utilization'] = (active_neurons / total_neurons) * 100
            stats['top_k_threshold'] = 0.0  # N/A for unconstrained

        return stats


# Convenience function for single-layer metrics (backward compatibility)
def compute_layer0_stats_manual(model, input_ids, config):
    """
    Compute Layer 0 statistics (backward compatible with current code).

    This is a wrapper around LayerMetricsCollector for Layer 0 only.
    """
    collector = LayerMetricsCollector(LayerMetricsConfig(
        n_layers=config.n_layer,
        layers_to_track=[0]  # Only Layer 0
    ))

    all_metrics = collector.compute_all_layers(model, input_ids, config)

    # Return Layer 0 stats in old format
    return {
        'active_neurons': all_metrics['layer_0_active_neurons'],
        'utilization': all_metrics['layer_0_utilization'],
        'sparsity': all_metrics['layer_0_sparsity'],
        'mean_activation': all_metrics['layer_0_mean_activation'],
        'max_activation': all_metrics['layer_0_max_activation'],
        'top_k_threshold': all_metrics.get('layer_0_top_k_threshold', 0.0),
    }
```

### Usage in Training Scripts

**Before (Current - Layer 0 only)**:
```python
# In train.py
from topk_constraint import compute_topk_stats, compute_unconstrained_stats

# Manually replicate Layer 0 computation
def compute_layer0_stats_manual(model, input_ids, config):
    # ... 30 lines of layer replication ...
    pass

# In training loop
layer0_stats = compute_layer0_stats_manual(model, x, config)
metrics = {
    'layer0_active_neurons': layer0_stats['active_neurons'],
    'layer0_utilization': layer0_stats['utilization'],
    ...
}
```

**After (Proposed - All layers)**:
```python
# In train.py
from src.models.layer_metrics import LayerMetricsCollector, LayerMetricsConfig

# One-time setup
layer_metrics_config = LayerMetricsConfig(
    n_layers=config.n_layer,
    layers_to_track=[0, 1, 2, 3],  # Or None for all layers
    compute_per_timestep=False,
    activation_threshold=0.0
)
layer_collector = LayerMetricsCollector(layer_metrics_config)

# In training loop (iteration % log_interval == 0)
layer_metrics = layer_collector.compute_all_layers(model, x, config)

# Merge into metrics dict
metrics = {
    'iteration': iteration,
    'train_loss': loss_val,
    ...
    **layer_metrics,  # layer_0_active_neurons, layer_1_active_neurons, etc.
}
```

### Benefits

1. **Modularity**: Metrics logic completely separated from training orchestration
2. **Reusability**: Same code works for any BDH experiment
3. **Extensibility**: Easy to add new layers or new metrics
4. **Backward Compatible**: Old `compute_layer0_stats_manual()` still works
5. **torch.compile Safe**: All metrics computed outside compiled graph
6. **Dashboard Ready**: Standard naming convention (`layer_N_metric_name`)

### Migration Path

**Phase 1** (Immediate):
- Keep current `compute_layer0_stats_manual()` in train.py
- Document the technique for future use

**Phase 2** (Next experiment):
- Create `src/models/layer_metrics.py` with full implementation
- Update one experiment to use `LayerMetricsCollector`
- Verify dashboard compatibility

**Phase 3** (Ongoing):
- Migrate all experiments to use centralized module
- Remove duplicated metric computation code
- Extend to track more layers as needed

### Dashboard Integration

**Current Dashboard Expectations**:
```python
# Dashboard reads from metrics.jsonl
{
    'layer_0_active_neurons': 21760,
    'layer_1_active_neurons': 45000,
    'layer_2_active_neurons': 89000,
    ...
}
```

**Dashboard Code** (already supports this):
```python
# src/utils/dashboard/components/live_metrics.py
def create_active_neurons_chart(all_metrics: List[Dict], n_layers: int = 12):
    for layer_idx in range(n_layers):
        layer_key = f'layer_{layer_idx}_active_neurons'
        iterations = [m['iteration'] for m in all_metrics if layer_key in m]
        active_counts = [m[layer_key] for m in all_metrics if layer_key in m]

        if active_counts:
            fig.add_trace(go.Scatter(
                x=iterations, y=active_counts,
                name=f'Layer {layer_idx}',
                ...
            ))
```

**No dashboard changes needed** - it already expects `layer_N_*` naming!

### Implementation Priority

**High Priority**:
- ✅ Layer 0 metrics working (current state)
- 🔲 Create `layer_metrics.py` module
- 🔲 Test with 2-3 layers in next experiment

**Medium Priority**:
- 🔲 Migrate existing experiments to use module
- 🔲 Add per-timestep granularity option
- 🔲 Add neuron-level tracking (which specific neurons fire)

**Low Priority**:
- 🔲 Temporal correlation tracking (neuron activation patterns over time)
- 🔲 Cross-layer activation flow analysis
- 🔲 Primitive-to-neuron mapping at higher layers

## Key Takeaway

**The technique that solved Layer 0 metrics generalizes perfectly to ALL layers:**

> "Don't compute metrics inside the compiled forward pass. Instead, replicate the layer computation with `torch.no_grad()` during logging intervals, computing metrics outside the optimization graph."

This is our **architectural pattern** for all future layer-wise metrics collection.
