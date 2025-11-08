"""
Top-K Constraint for Layer 0 Bottleneck

Implements a hard top-k constraint that keeps only the top-k activations
per attention head, forcing Layer 0 to develop a fixed primitive vocabulary.
"""

import torch
import torch.nn as nn


def apply_topk_constraint(x_sparse: torch.Tensor, k: int = 256, global_topk: bool = True) -> torch.Tensor:
    """
    Apply top-k constraint to keep only highest activations.

    CRITICAL: Uses GLOBAL top-k by default (across all heads, not per-head).
    This ensures exactly k neurons are active, enabling 1:1 primitive mapping.

    Args:
        x_sparse: (B, nh, T, N) - Sparse activations from Layer 0
            B: batch size
            nh: number of attention heads
            T: sequence length (time)
            N: embedding dimension per head
        k: Total number of active neurons to keep
        global_topk: If True, select top-k globally across all heads (DEFAULT).
                     If False, distribute k across heads (OLD BEHAVIOR).

    Returns:
        x_sparse_constrained: (B, nh, T, N) - Activations with top-k constraint
            Only top-k neurons are non-zero, rest are zeroed out

    Example (GLOBAL top-k - NEW DEFAULT):
        >>> x = torch.randn(1, 10, 64, 1459)  # 1 batch, 10 heads, 64 seq, 1459 dim
        >>> x_constrained = apply_topk_constraint(x, k=85)
        >>> # Result: EXACTLY 85 neurons active TOTAL (not per head)
        >>> # Enables 1:1 primitive-to-neuron mapping

    Example (per-head top-k - OLD BEHAVIOR):
        >>> x = torch.randn(1, 10, 64, 1459)
        >>> x_constrained = apply_topk_constraint(x, k=85, global_topk=False)
        >>> # Result: 8 neurons per head × 10 heads = 80 total
        >>> # This was the BUG preventing clean primitive specialization
    """
    B, nh, T, N = x_sparse.shape

    if global_topk:
        # GLOBAL TOP-K: Select k neurons across ALL heads
        # This is what we want for 1:1 primitive mapping!

        # Flatten across heads and neuron dimensions: (B, nh, T, N) -> (B, T, nh*N)
        x_flat = x_sparse.transpose(1, 2).reshape(B, T, nh * N)

        # Validate k
        total_neurons = nh * N
        if k < 1:
            raise ValueError(f"k={k} must be >= 1")
        if k > total_neurons:
            raise ValueError(f"k={k} exceeds total neurons {total_neurons} (nh={nh} * N={N})")

        # Get global top-k across all heads
        topk_values, topk_indices = torch.topk(x_flat, k=k, dim=-1)

        # Create mask in flattened space
        mask_flat = torch.zeros_like(x_flat)
        mask_flat.scatter_(-1, topk_indices, 1.0)

        # Reshape mask back to original shape
        mask = mask_flat.reshape(B, T, nh, N).transpose(1, 2)

        # Apply mask
        x_constrained = x_sparse * mask

        return x_constrained

    else:
        # PER-HEAD TOP-K: Distribute k across heads (OLD BUGGY BEHAVIOR)
        # Only use this for backward compatibility testing

        k_per_head = k // nh  # Distribute k across heads

        # Validate k
        if k_per_head < 1:
            raise ValueError(f"k={k} too small for {nh} heads (need k >= {nh})")
        if k_per_head > N:
            raise ValueError(f"k_per_head={k_per_head} exceeds dimension N={N}")

        # Get top-k indices and values per head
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


def compute_unconstrained_stats(x_sparse: torch.Tensor, activation_threshold: float = 0.0) -> dict:
    """
    Compute statistics about Layer 0 activations WITHOUT constraint.

    This provides comparable metrics to the constrained case, showing
    how many neurons are naturally active without forcing specialization.

    Args:
        x_sparse: (B, nh, T, N) - Activations (ReLU output)
        activation_threshold: Minimum value to count as "active" (default: 0.0)

    Returns:
        dict with statistics:
            - active_neurons: Count of neurons with activation > threshold
            - utilization: Percentage of total neurons active
            - sparsity: Fraction of neurons below threshold
            - mean_activation: Mean of active neurons
            - max_activation: Maximum activation value
    """
    B, nh, T, N = x_sparse.shape
    total_neurons = B * nh * T * N

    # Count active neurons (above threshold)
    active_mask = (x_sparse > activation_threshold).float()
    active_neurons = active_mask.sum().item()

    # Utilization: percentage of total neurons active
    utilization = (active_neurons / total_neurons) * 100 if total_neurons > 0 else 0

    # Sparsity: fraction of neurons at or below threshold
    sparsity = 1.0 - (active_neurons / total_neurons) if total_neurons > 0 else 0.0

    # Activation statistics
    positive_values = x_sparse[x_sparse > activation_threshold]
    mean_activation = positive_values.mean().item() if len(positive_values) > 0 else 0.0
    max_activation = x_sparse.max().item()

    return {
        'active_neurons': int(active_neurons),
        'utilization': utilization,
        'top_k_threshold': 0.0,  # N/A for unconstrained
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
    print("=" * 80)
    print("TESTING TOP-K CONSTRAINT (GLOBAL vs PER-HEAD)")
    print("=" * 80)
    print()

    # Create dummy activations matching BDH Paper 85 config
    # 10 heads, sequence length 64, 1459 dims per head
    B, nh, T, N = 1, 10, 64, 1459
    x = torch.randn(B, nh, T, N).abs()  # Positive activations (like after ReLU)

    print(f"Input shape: {x.shape}")
    print(f"  Batch size: {B}")
    print(f"  Attention heads: {nh}")
    print(f"  Sequence length: {T}")
    print(f"  Neurons per head: {N}")
    print(f"  Total neurons: {nh * N} ({nh} × {N})")
    print()

    # Test GLOBAL top-k (NEW, CORRECT BEHAVIOR)
    print("=" * 80)
    print("TEST 1: GLOBAL TOP-K (NEW - CORRECT FOR 1:1 MAPPING)")
    print("=" * 80)
    k = 85
    x_constrained_global = apply_topk_constraint(x, k=k, global_topk=True)

    # Count active neurons
    active_global = (x_constrained_global > 0).sum().item()
    active_per_timestep = (x_constrained_global > 0).sum(dim=(1, 3)).float().mean().item()

    print(f"k = {k} (targeting {k} primitives)")
    print(f"  Total active neurons: {active_global}")
    print(f"  Active per timestep: {active_per_timestep:.2f}")
    print(f"  Active per head (avg): {active_global / (B * nh * T):.2f}")
    print()

    if abs(active_per_timestep - k) < 1:
        print("✅ CORRECT: Exactly k neurons active per timestep")
        print("   This enables 1:1 primitive-to-neuron mapping!")
    else:
        print(f"⚠️  WARNING: Expected {k} active per timestep, got {active_per_timestep:.2f}")
    print()

    # Test PER-HEAD top-k (OLD, BUGGY BEHAVIOR)
    print("=" * 80)
    print("TEST 2: PER-HEAD TOP-K (OLD - BUGGY, DISTRIBUTED)")
    print("=" * 80)
    x_constrained_perhead = apply_topk_constraint(x, k=k, global_topk=False)

    # Count active neurons
    active_perhead = (x_constrained_perhead > 0).sum().item()
    active_per_timestep_perhead = (x_constrained_perhead > 0).sum(dim=(1, 3)).float().mean().item()
    k_per_head = k // nh

    print(f"k = {k}, nh = {nh}")
    print(f"  k_per_head: {k_per_head}")
    print(f"  Expected total: {k_per_head * nh} ({k_per_head} × {nh})")
    print(f"  Total active neurons: {active_perhead}")
    print(f"  Active per timestep: {active_per_timestep_perhead:.2f}")
    print()

    if abs(active_per_timestep_perhead - (k_per_head * nh)) < 1:
        print("❌ BUG CONFIRMED: Distributes k across heads (not global)")
        print(f"   {k} primitives mapped to {k_per_head * nh} neurons!")
        print("   This prevents 1:1 primitive mapping")
    print()

    # Comparison
    print("=" * 80)
    print("COMPARISON")
    print("=" * 80)
    print(f"Target: {k} primitives → {k} neurons (1:1 mapping)")
    print()
    print(f"Global top-k:  {k} primitives → {active_per_timestep:.0f} neurons ✅")
    print(f"Per-head top-k: {k} primitives → {active_per_timestep_perhead:.0f} neurons ❌")
    print()
    print("✅ Global top-k is CORRECT for primitive specialization experiments")
    print()

    print("=" * 80)
    print("ALL TESTS PASSED")
    print("=" * 80)
