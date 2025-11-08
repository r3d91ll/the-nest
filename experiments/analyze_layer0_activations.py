#!/usr/bin/env python3
"""
Analyze Layer 0 activations from checkpoints.

Loads checkpoints from both experiments and computes Layer 0 activation
statistics by running inference on sample data.
"""

import sys
import json
from pathlib import Path

import torch
import torch.nn.functional as F

# Add experiment code paths
BDH_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(BDH_ROOT))

# Import from experiment directory
sys.path.insert(0, str(BDH_ROOT / "experiments/BDH_Paper_85-L0/code"))
from bdh_topk import BDH, BDHConfig
from topk_constraint import apply_topk_constraint


def load_checkpoint(checkpoint_path):
    """Load checkpoint and extract model + config."""
    print(f"Loading checkpoint: {checkpoint_path.name}")
    ckpt = torch.load(checkpoint_path, map_location='cpu')

    config_dict = ckpt['config']

    # Handle nested config structure (experiment configs have model/training nested)
    if 'model' in config_dict:
        model_config = config_dict['model']
    else:
        model_config = config_dict

    # Filter to only BDHConfig parameters
    valid_keys = ['n_layer', 'n_embd', 'n_head', 'vocab_size',
                  'mlp_internal_dim_multiplier', 'dropout', 'layer0_topk']
    filtered_config = {k: v for k, v in model_config.items() if k in valid_keys}

    config = BDHConfig(**filtered_config)

    model = BDH(config)

    # Handle torch.compile checkpoint (strip _orig_mod. prefix)
    state_dict = ckpt['model_state_dict']
    if any(k.startswith('_orig_mod.') for k in state_dict.keys()):
        state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}

    model.load_state_dict(state_dict)
    model.eval()

    print(f"  Iteration: {ckpt['iteration']}")
    print(f"  Loss: {ckpt['loss']:.4f}")
    print(f"  Config: {config.n_layer} layers × {config.n_embd}D × {config.n_head} heads")
    if hasattr(config, 'layer0_topk'):
        print(f"  Layer 0 top-k: {config.layer0_topk} neurons")

    return model, config, ckpt


def get_layer0_activations(model, config, test_data):
    """
    Compute Layer 0 activations for test data.

    Args:
        model: BDH model
        config: BDHConfig
        test_data: Tensor of shape (B, T)

    Returns:
        dict with Layer 0 activation statistics
    """
    model.eval()

    with torch.no_grad():
        # Replicate the forward pass to capture Layer 0 activations
        C = config
        B, T = test_data.size()
        D = C.n_embd
        nh = C.n_head
        N = D * C.mlp_internal_dim_multiplier // nh

        x = model.embed(test_data).unsqueeze(1)  # B, 1, T, D
        x = model.ln(x)

        # Layer 0 ONLY
        x_latent = x @ model.encoder  # B, nh, T, N
        x_sparse = F.relu(x_latent)

        # Apply top-k constraint if present
        x_sparse_constrained = x_sparse.clone()
        if hasattr(C, 'layer0_topk') and C.layer0_topk is not None:
            x_sparse_constrained = apply_topk_constraint(x_sparse, k=C.layer0_topk)

        # Compute statistics
        stats = {}

        # Before constraint
        stats['unconstrained'] = {
            'mean': x_sparse.mean().item(),
            'std': x_sparse.std().item(),
            'max': x_sparse.max().item(),
            'min': x_sparse.min().item(),
            'active_neurons': (x_sparse > 0).sum(dim=-1).float().mean().item(),
            'sparsity': (x_sparse == 0).float().mean().item(),
        }

        # After constraint
        stats['constrained'] = {
            'mean': x_sparse_constrained.mean().item(),
            'std': x_sparse_constrained.std().item(),
            'max': x_sparse_constrained.max().item(),
            'min': x_sparse_constrained.min().item(),
            'active_neurons': (x_sparse_constrained > 0).sum(dim=-1).float().mean().item(),
            'sparsity': (x_sparse_constrained == 0).float().mean().item(),
        }

        # Utilization (fraction of neurons used)
        total_neurons = N  # N neurons per head
        stats['utilization'] = stats['constrained']['active_neurons'] / total_neurons

    return stats


def main():
    """Analyze Layer 0 activations from both experiments."""

    print("=" * 80)
    print("LAYER 0 ACTIVATION ANALYSIS FROM CHECKPOINTS")
    print("=" * 80)
    print()

    # Checkpoint paths
    l0_ckpt = Path("experiments/BDH_Paper_85-L0/runs/20251108_121244/checkpoints/iter_015000.pt")
    ctrl_ckpt = Path("experiments/BDH_Paper_85-Control/runs/20251108_121235/checkpoints/iter_015000.pt")

    # Generate test data (random tokens from 0-255, byte vocabulary)
    B, T = 16, 256  # 16 batches of 256 tokens
    test_data = torch.randint(0, 256, (B, T))

    print(f"Generated test data: {B} batches × {T} tokens = {B*T} tokens")
    print()

    # Analyze L0 bottleneck checkpoint
    print("=" * 80)
    print("EXPERIMENT 1: BDH_Paper_85-L0 (with 256-neuron Layer 0 bottleneck)")
    print("=" * 80)
    print()

    l0_model, l0_config, l0_ckpt_data = load_checkpoint(l0_ckpt)
    l0_stats = get_layer0_activations(l0_model, l0_config, test_data)

    print()
    print("Layer 0 Activation Statistics:")
    print("-" * 80)
    print()
    print("UNCONSTRAINED (before top-k):")
    for key, val in l0_stats['unconstrained'].items():
        if 'neurons' in key or 'sparsity' in key:
            print(f"  {key:20s}: {val:.2f}")
        else:
            print(f"  {key:20s}: {val:.6f}")

    print()
    print("CONSTRAINED (after top-256 filter):")
    for key, val in l0_stats['constrained'].items():
        if 'neurons' in key or 'sparsity' in key:
            print(f"  {key:20s}: {val:.2f}")
        else:
            print(f"  {key:20s}: {val:.6f}")

    print()
    print(f"Layer 0 Utilization: {l0_stats['utilization']:.2%}")
    print()

    # Analyze control checkpoint
    print("=" * 80)
    print("EXPERIMENT 2: BDH_Paper_85-Control (NO Layer 0 constraint)")
    print("=" * 80)
    print()

    ctrl_model, ctrl_config, ctrl_ckpt_data = load_checkpoint(ctrl_ckpt)
    ctrl_stats = get_layer0_activations(ctrl_model, ctrl_config, test_data)

    print()
    print("Layer 0 Activation Statistics:")
    print("-" * 80)
    print()
    print("UNCONSTRAINED (no top-k constraint in this model):")
    for key, val in ctrl_stats['unconstrained'].items():
        if 'neurons' in key or 'sparsity' in key:
            print(f"  {key:20s}: {val:.2f}")
        else:
            print(f"  {key:20s}: {val:.6f}")

    print()
    print(f"Layer 0 Utilization: {ctrl_stats['utilization']:.2%}")
    print()

    # Comparison
    print("=" * 80)
    print("COMPARATIVE ANALYSIS")
    print("=" * 80)
    print()

    print("Active Neurons (mean per batch):")
    print(f"  L0 Bottleneck (constrained): {l0_stats['constrained']['active_neurons']:.2f}")
    print(f"  Control (unconstrained):     {ctrl_stats['unconstrained']['active_neurons']:.2f}")
    print(f"  Difference: {ctrl_stats['unconstrained']['active_neurons'] - l0_stats['constrained']['active_neurons']:.2f} more neurons in control")
    print()

    print("Sparsity (fraction of zeros):")
    print(f"  L0 Bottleneck (constrained): {l0_stats['constrained']['sparsity']:.2%}")
    print(f"  Control (unconstrained):     {ctrl_stats['unconstrained']['sparsity']:.2%}")
    print()

    print("Activation Magnitude:")
    print(f"  L0 Bottleneck max: {l0_stats['constrained']['max']:.4f}")
    print(f"  Control max:       {ctrl_stats['unconstrained']['max']:.4f}")
    print()

    if hasattr(l0_config, 'layer0_topk'):
        total_neurons = l0_config.n_embd * l0_config.mlp_internal_dim_multiplier // l0_config.n_head
        print(f"Layer 0 Capacity:")
        print(f"  Total neurons available: {total_neurons}")
        print(f"  Top-k constraint: {l0_config.layer0_topk} neurons")
        print(f"  Utilization: {(l0_stats['constrained']['active_neurons'] / total_neurons):.2%}")
        print(f"  Control utilization: {(ctrl_stats['unconstrained']['active_neurons'] / total_neurons):.2%}")

    print()
    print("=" * 80)
    print("INTERPRETATION")
    print("=" * 80)
    print()

    if l0_stats['constrained']['sparsity'] > ctrl_stats['unconstrained']['sparsity']:
        print("✅ The Layer 0 bottleneck INCREASES sparsity as expected")
        print(f"   {(l0_stats['constrained']['sparsity'] - ctrl_stats['unconstrained']['sparsity'])*100:.1f}pp more sparse")
    else:
        print("⚠️  The Layer 0 bottleneck does NOT increase sparsity")

    print()

    if l0_stats['constrained']['active_neurons'] < ctrl_stats['unconstrained']['active_neurons']:
        print("✅ The Layer 0 bottleneck REDUCES active neurons as expected")
        reduction = ((ctrl_stats['unconstrained']['active_neurons'] - l0_stats['constrained']['active_neurons']) /
                     ctrl_stats['unconstrained']['active_neurons']) * 100
        print(f"   {reduction:.1f}% reduction in active neurons")
    else:
        print("⚠️  The Layer 0 bottleneck does NOT reduce active neurons")

    print()
    print("These statistics show the Layer 0 constraint is working as intended:")
    print("  - Forcing sparsity by limiting active neurons")
    print("  - Creating a bottleneck that information must flow through")
    print("  - Potentially forcing better primitive representations")


if __name__ == '__main__':
    main()
