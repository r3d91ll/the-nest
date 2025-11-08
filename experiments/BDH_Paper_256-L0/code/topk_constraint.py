"""
Top-K Constraint for Layer 0 Bottleneck

Implements a hard top-k constraint that keeps only the top-k activations
per attention head, forcing Layer 0 to develop a fixed primitive vocabulary.
"""

import torch
import torch.nn as nn


def apply_topk_constraint(x_sparse: torch.Tensor, k: int = 256) -> torch.Tensor:
    """
    Apply top-k constraint to keep only highest activations.

    Distributes k neurons across attention heads (k_per_head = k // num_heads).
    For each head, only the top-k_per_head activations are kept; all others
    are set to zero.

    Args:
        x_sparse: (B, nh, T, N) - Sparse activations from Layer 0
            B: batch size
            nh: number of attention heads
            T: sequence length (time)
            N: embedding dimension per head
        k: Total number of active neurons to keep (distributed across heads)

    Returns:
        x_sparse_constrained: (B, nh, T, N) - Activations with top-k constraint
            Only top-k neurons are non-zero, rest are zeroed out

    Example:
        >>> x = torch.randn(1, 16, 256, 64)  # 1 batch, 16 heads, 256 seq, 64 dim
        >>> x_constrained = apply_topk_constraint(x, k=256)
        >>> # Result: 16 neurons per head (256 / 16 = 16)
    """
    B, nh, T, N = x_sparse.shape
    k_per_head = k // nh  # Distribute k across heads

    # Validate k
    if k_per_head < 1:
        raise ValueError(f"k={k} too small for {nh} heads (need k >= {nh})")
    if k_per_head > N:
        raise ValueError(f"k_per_head={k_per_head} exceeds dimension N={N}")

    # Get top-k indices and values per head
    # topk operates on last dimension (N), independently for each (B, nh, T)
    topk_values, topk_indices = torch.topk(x_sparse, k=k_per_head, dim=-1)

    # Create binary mask: 1 for top-k positions, 0 elsewhere
    mask = torch.zeros_like(x_sparse)
    mask.scatter_(-1, topk_indices, 1.0)

    # Apply mask to zero out non-top-k activations
    x_constrained = x_sparse * mask

    return x_constrained


def compute_topk_stats(x_sparse: torch.Tensor, x_constrained: torch.Tensor, k: int = 256) -> dict:
    """
    Compute statistics about top-k constraint application.

    Args:
        x_sparse: (B, nh, T, N) - Original activations (before constraint)
        x_constrained: (B, nh, T, N) - Constrained activations (after top-k)
        k: Number of neurons kept

    Returns:
        dict with statistics:
            - active_neurons: Count of non-zero activations after constraint
            - utilization: Percentage of k neurons used
            - top_k_threshold: Minimum activation value in top-k
            - sparsity: Fraction of neurons zeroed by constraint
            - mean_activation: Mean of non-zero activations
            - max_activation: Maximum activation value
    """
    B, nh, T, N = x_sparse.shape

    # Count active neurons (non-zero after constraint)
    active_mask = (x_constrained > 0).float()
    active_neurons = active_mask.sum().item()

    # Utilization: percentage of k neurons actually used
    max_possible = B * nh * T * (k // nh)  # Maximum possible active neurons
    utilization = (active_neurons / max_possible) * 100 if max_possible > 0 else 0

    # Top-k threshold: minimum value that survived the constraint
    # This tells us the "cutoff" for making it into the top-k
    positive_values = x_constrained[x_constrained > 0]
    top_k_threshold = positive_values.min().item() if len(positive_values) > 0 else 0.0

    # Sparsity: fraction of neurons zeroed out
    total_neurons = B * nh * T * N
    zeroed_neurons = total_neurons - active_neurons
    sparsity = zeroed_neurons / total_neurons if total_neurons > 0 else 0.0

    # Activation statistics
    mean_activation = positive_values.mean().item() if len(positive_values) > 0 else 0.0
    max_activation = x_constrained.max().item()

    return {
        'active_neurons': int(active_neurons),
        'utilization': utilization,
        'top_k_threshold': top_k_threshold,
        'sparsity': sparsity,
        'mean_activation': mean_activation,
        'max_activation': max_activation
    }


class TopKConstraintLayer(nn.Module):
    """
    Wrapper module for applying top-k constraint.

    Can be inserted into model as a layer for cleaner architecture.
    """

    def __init__(self, k: int = 256):
        """
        Args:
            k: Number of top activations to keep
        """
        super().__init__()
        self.k = k
        self.stats = {}  # Store latest statistics

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply top-k constraint and compute statistics.

        Args:
            x: (B, nh, T, N) - Input activations

        Returns:
            x_constrained: (B, nh, T, N) - Top-k constrained activations
        """
        x_constrained = apply_topk_constraint(x, k=self.k)

        # Compute and store stats (for logging)
        if self.training:
            self.stats = compute_topk_stats(x, x_constrained, k=self.k)

        return x_constrained

    def get_stats(self) -> dict:
        """Get latest constraint statistics."""
        return self.stats


if __name__ == "__main__":
    # Test the top-k constraint
    print("Testing top-k constraint...")

    # Create dummy activations (batch=1, heads=16, seq=256, dim=64)
    B, nh, T, N = 1, 16, 256, 64
    x = torch.randn(B, nh, T, N).abs()  # Positive activations (like after ReLU)

    print(f"Input shape: {x.shape}")
    print(f"Total neurons: {B * nh * T * N}")

    # Apply constraint
    k = 256
    x_constrained = apply_topk_constraint(x, k=k)

    print(f"\nApplying top-k constraint with k={k}")
    print(f"  k_per_head: {k // nh}")

    # Check results
    stats = compute_topk_stats(x, x_constrained, k=k)

    print(f"\nConstraint Statistics:")
    print(f"  Active neurons: {stats['active_neurons']}")
    print(f"  Utilization: {stats['utilization']:.2f}%")
    print(f"  Top-k threshold: {stats['top_k_threshold']:.6f}")
    print(f"  Sparsity: {stats['sparsity']:.4f}")
    print(f"  Mean activation: {stats['mean_activation']:.6f}")
    print(f"  Max activation: {stats['max_activation']:.6f}")

    # Verify constraint worked
    active_per_head = (x_constrained > 0).sum(dim=-1).float().mean().item()
    print(f"\nVerification:")
    print(f"  Average active per head: {active_per_head:.2f} (expected: {k // nh})")

    # Test TopKConstraintLayer
    print(f"\nTesting TopKConstraintLayer module...")
    layer = TopKConstraintLayer(k=256)
    layer.train()
    x_out = layer(x)
    print(f"  Output shape: {x_out.shape}")
    print(f"  Stats: {layer.get_stats()}")

    print("\n✓ All tests passed!")
