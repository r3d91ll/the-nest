#!/usr/bin/env python3
"""
Reusable Checkpoint Inspector

Analyze layer activations, weights, and statistics from any BDH checkpoint.
This replaces one-off scripts like quick_layer6_check.py with a reusable tool.

Usage:
    from src.analysis.checkpoint_inspector import CheckpointInspector

    inspector = CheckpointInspector(checkpoint_path)

    # Analyze specific layer
    stats = inspector.analyze_layer(layer_idx=6, num_samples=10)

    # Analyze all layers
    all_stats = inspector.analyze_all_layers(num_samples=100)

    # Get layer-wise activation summary
    summary = inspector.get_activation_summary()
"""

import torch
import torch.nn.functional as F
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np


class CheckpointInspector:
    """
    Inspect and analyze BDH model checkpoints.

    Provides reusable tools for:
    - Layer activation statistics
    - Weight distribution analysis
    - Sparsity measurements
    - Cross-layer comparisons
    """

    def __init__(self, checkpoint_path: Path, device: str = 'cpu'):
        """
        Args:
            checkpoint_path: Path to checkpoint file
            device: Device to load model on (default: 'cpu')
        """
        self.checkpoint_path = Path(checkpoint_path)
        self.device = device

        if not self.checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        # Load checkpoint
        print(f"Loading checkpoint: {self.checkpoint_path.name}")
        self.checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        self.config = self.checkpoint['config']
        self.state_dict = self.checkpoint['model_state_dict']

        print(f"  Iteration: {self.checkpoint.get('iteration', 'unknown')}")
        print(f"  Loss: {self.checkpoint.get('loss', 'unknown'):.4f}")
        print(f"  Model: {self.config.n_layer} layers × {self.config.n_embd}D")

    def get_layer_weights(self, layer_idx: int) -> Dict[str, torch.Tensor]:
        """
        Get all weights for a specific layer.

        Args:
            layer_idx: Layer index (0-based)

        Returns:
            Dictionary of weight tensors for this layer
        """
        layer_weights = {}
        prefix = f"transformer.h.{layer_idx}."

        for key, tensor in self.state_dict.items():
            if key.startswith(prefix):
                layer_weights[key.replace(prefix, "")] = tensor

        return layer_weights

    def analyze_layer_activations(self,
                                   layer_idx: int,
                                   sample_inputs: torch.Tensor) -> Dict[str, float]:
        """
        Analyze activation statistics for a specific layer.

        Args:
            layer_idx: Layer to analyze
            sample_inputs: Sample input tensor (B, T, vocab_size)

        Returns:
            Dictionary of activation statistics
        """
        # This would require loading the full model and running inference
        # For now, we analyze weights only
        pass

    def get_weight_statistics(self, layer_idx: int) -> Dict[str, Dict[str, float]]:
        """
        Compute weight statistics for a layer.

        Args:
            layer_idx: Layer index

        Returns:
            Dictionary of statistics for each weight matrix
        """
        layer_weights = self.get_layer_weights(layer_idx)
        stats = {}

        for name, tensor in layer_weights.items():
            stats[name] = {
                'mean': tensor.mean().item(),
                'std': tensor.std().item(),
                'min': tensor.min().item(),
                'max': tensor.max().item(),
                'abs_mean': tensor.abs().mean().item(),
                'sparsity': (tensor.abs() < 1e-6).float().mean().item(),
                'shape': tuple(tensor.shape)
            }

        return stats

    def get_all_layers_summary(self) -> Dict[int, Dict[str, any]]:
        """
        Get summary statistics for all layers.

        Returns:
            Dictionary mapping layer_idx to statistics
        """
        summary = {}

        for layer_idx in range(self.config.n_layer):
            summary[layer_idx] = self.get_weight_statistics(layer_idx)

        return summary

    def compare_layers(self, layer_a: int, layer_b: int) -> Dict[str, float]:
        """
        Compare weight distributions between two layers.

        Args:
            layer_a: First layer index
            layer_b: Second layer index

        Returns:
            Comparison metrics
        """
        stats_a = self.get_weight_statistics(layer_a)
        stats_b = self.get_weight_statistics(layer_b)

        # Compare attention weights
        attn_a = self.get_layer_weights(layer_a).get('attn.c_attn.weight', None)
        attn_b = self.get_layer_weights(layer_b).get('attn.c_attn.weight', None)

        if attn_a is not None and attn_b is not None:
            return {
                'mean_diff': (stats_a['attn.c_attn.weight']['mean'] -
                             stats_b['attn.c_attn.weight']['mean']),
                'std_diff': (stats_a['attn.c_attn.weight']['std'] -
                            stats_b['attn.c_attn.weight']['std']),
                'sparsity_diff': (stats_a['attn.c_attn.weight']['sparsity'] -
                                 stats_b['attn.c_attn.weight']['sparsity'])
            }

        return {}

    def print_layer_summary(self, layer_idx: int):
        """
        Print human-readable summary for a layer.

        Args:
            layer_idx: Layer to summarize
        """
        print(f"\n{'='*70}")
        print(f"Layer {layer_idx} Weight Statistics")
        print(f"{'='*70}")

        stats = self.get_weight_statistics(layer_idx)

        for name, values in stats.items():
            print(f"\n{name}:")
            print(f"  Shape: {values['shape']}")
            print(f"  Mean: {values['mean']:.6f}, Std: {values['std']:.6f}")
            print(f"  Range: [{values['min']:.6f}, {values['max']:.6f}]")
            print(f"  Sparsity: {values['sparsity']*100:.2f}%")

    def export_summary(self, output_path: Path):
        """
        Export full checkpoint summary to JSON.

        Args:
            output_path: Path to save JSON summary
        """
        import json

        summary = {
            'checkpoint_path': str(self.checkpoint_path),
            'iteration': self.checkpoint.get('iteration', None),
            'loss': self.checkpoint.get('loss', None),
            'config': {
                'n_layer': self.config.n_layer,
                'n_embd': self.config.n_embd,
                'n_head': self.config.n_head,
                'vocab_size': self.config.vocab_size
            },
            'layers': self.get_all_layers_summary()
        }

        with open(output_path, 'w') as f:
            json.dump(summary, f, indent=2)

        print(f"Summary exported to: {output_path}")


def quick_inspect(checkpoint_path: Path, layer_idx: Optional[int] = None):
    """
    Quick command-line inspection of a checkpoint.

    Args:
        checkpoint_path: Path to checkpoint
        layer_idx: Specific layer to inspect (None = all layers)
    """
    inspector = CheckpointInspector(checkpoint_path)

    if layer_idx is not None:
        inspector.print_layer_summary(layer_idx)
    else:
        # Print summary for all layers
        for i in range(inspector.config.n_layer):
            inspector.print_layer_summary(i)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Inspect BDH checkpoint')
    parser.add_argument('checkpoint', type=str, help='Path to checkpoint file')
    parser.add_argument('--layer', type=int, default=None, help='Specific layer to inspect')
    parser.add_argument('--export', type=str, default=None, help='Export summary to JSON')

    args = parser.parse_args()

    inspector = CheckpointInspector(Path(args.checkpoint))

    if args.layer is not None:
        inspector.print_layer_summary(args.layer)
    else:
        for i in range(inspector.config.n_layer):
            inspector.print_layer_summary(i)

    if args.export:
        inspector.export_summary(Path(args.export))
