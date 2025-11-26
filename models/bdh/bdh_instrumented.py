"""
Instrumented BDH for Conveyance Framework Measurements

This extends the base BDH to capture:
1. Synapse matrices (encoder/decoder weights) during inference
2. Activation sparsity at each layer
3. Hebbian strengthening patterns (xy_sparse)
4. Intermediate representations for geometric analysis
"""

import torch
import torch.nn.functional as F
from torch import nn
from .model import BDH, BDHConfig
from typing import Dict, List
import numpy as np


class InstrumentedBDH(BDH):
    """BDH with hooks to extract internal states for Conveyance analysis"""

    def __init__(self, config: BDHConfig):
        super().__init__(config)
        self.capture_internals = False
        self.internals = {}

    def enable_capture(self):
        """Enable capturing internal activations"""
        self.capture_internals = True
        self.internals = {
            'x_sparse': [],          # Sparse activations per layer
            'xy_sparse': [],         # Hebbian products per layer
            'embeddings': [],        # Token embeddings
            'layer_outputs': [],     # Output of each layer
            'synapse_usage': [],     # Which synapses are active
        }

    def disable_capture(self):
        """Disable capture and clear memory"""
        self.capture_internals = False
        self.internals = {}

    def get_sparsity_stats(self) -> Dict:
        """Compute sparsity statistics from captured activations"""
        if not self.internals:
            return {}

        stats = {}

        # Activation sparsity per layer
        for layer_idx, x_sparse in enumerate(self.internals['x_sparse']):
            # x_sparse shape: (B, nh, T, N)
            total_activations = x_sparse.numel()
            active_count = (x_sparse > 0).sum().item()
            sparsity = active_count / total_activations

            stats[f'layer_{layer_idx}_sparsity'] = sparsity
            stats[f'layer_{layer_idx}_mean_activation'] = x_sparse.mean().item()
            stats[f'layer_{layer_idx}_max_activation'] = x_sparse.max().item()

        # Hebbian product sparsity
        for layer_idx, xy in enumerate(self.internals['xy_sparse']):
            total = xy.numel()
            active = (xy > 0).sum().item()
            stats[f'layer_{layer_idx}_hebbian_sparsity'] = active / total
            stats[f'layer_{layer_idx}_hebbian_mean'] = xy.mean().item()

        # Overall statistics
        all_sparse = torch.cat([x.flatten() for x in self.internals['x_sparse']])
        stats['overall_sparsity'] = (all_sparse > 0).float().mean().item()
        stats['overall_mean_activation'] = all_sparse.mean().item()

        return stats

    def get_synapse_matrices(self) -> Dict:
        """Extract synapse weight matrices"""
        return {
            'encoder': self.encoder.detach().cpu().numpy(),      # (nh, D, N)
            'decoder': self.decoder.detach().cpu().numpy(),      # (nh * N, D)
            'encoder_v': self.encoder_v.detach().cpu().numpy(),  # (nh, D, N)
            'lm_head': self.lm_head.detach().cpu().numpy(),      # (D, vocab_size)
        }

    def forward(self, idx, targets=None):
        """Forward pass with optional internal state capture"""
        C = self.config

        B, T = idx.size()
        D = C.n_embd
        nh = C.n_head
        N = D * C.mlp_internal_dim_multiplier // nh

        x = self.embed(idx).unsqueeze(1)
        x = self.ln(x)

        if self.capture_internals:
            self.internals['embeddings'].append(x.detach().cpu())

        for level in range(C.n_layer):
            x_latent = x @ self.encoder
            x_sparse = F.relu(x_latent)  # Sparse positive activations

            if self.capture_internals:
                self.internals['x_sparse'].append(x_sparse.detach().cpu())

            yKV = self.attn(
                Q=x_sparse,
                K=x_sparse,
                V=x,
            )
            yKV = self.ln(yKV)

            y_latent = yKV @ self.encoder_v
            y_sparse = F.relu(y_latent)
            xy_sparse = x_sparse * y_sparse  # Hebbian strengthening!

            if self.capture_internals:
                self.internals['xy_sparse'].append(xy_sparse.detach().cpu())
                # Track which synapses are significantly activated
                synapse_mask = (xy_sparse > xy_sparse.mean() + xy_sparse.std()).float()
                self.internals['synapse_usage'].append(synapse_mask.detach().cpu())

            xy_sparse = self.drop(xy_sparse)

            yMLP = (
                xy_sparse.transpose(1, 2).reshape(B, 1, T, N * nh) @ self.decoder
            )
            y = self.ln(yMLP)
            x = self.ln(x + y)

            if self.capture_internals:
                self.internals['layer_outputs'].append(x.detach().cpu())

        logits = x.view(B, T, D) @ self.lm_head
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        return logits, loss


def analyze_activation_patterns(model: InstrumentedBDH, data_loader, num_batches=10):
    """Analyze activation patterns across multiple batches"""
    model.eval()
    model.enable_capture()

    all_stats = []

    with torch.no_grad():
        for batch_idx, (x, y) in enumerate(data_loader):
            if batch_idx >= num_batches:
                break

            model.internals = {
                'x_sparse': [],
                'xy_sparse': [],
                'embeddings': [],
                'layer_outputs': [],
                'synapse_usage': [],
            }

            logits, loss = model(x, y)
            stats = model.get_sparsity_stats()
            stats['loss'] = loss.item()
            all_stats.append(stats)

    model.disable_capture()

    # Aggregate statistics
    aggregated = {}
    for key in all_stats[0].keys():
        values = [s[key] for s in all_stats]
        aggregated[key] = {
            'mean': np.mean(values),
            'std': np.std(values),
            'min': np.min(values),
            'max': np.max(values),
        }

    return aggregated


def extract_embeddings_for_conveyance(model: InstrumentedBDH, texts, device='cuda'):
    """Extract layer-wise embeddings for Conveyance geometric analysis"""
    model.eval()
    model.enable_capture()

    # Encode texts
    inputs = []
    for text in texts:
        tokens = torch.tensor(bytearray(text, 'utf-8'), dtype=torch.long)
        inputs.append(tokens)

    # Pad to same length
    max_len = max(len(t) for t in inputs)
    padded = torch.zeros((len(inputs), max_len), dtype=torch.long, device=device)
    for i, tokens in enumerate(inputs):
        padded[i, :len(tokens)] = tokens.to(device)

    with torch.no_grad():
        logits, _ = model(padded)

    # Extract embeddings from each layer
    embeddings_by_layer = {
        'input': model.internals['embeddings'][0].numpy(),  # Initial embeddings
    }

    for layer_idx, layer_out in enumerate(model.internals['layer_outputs']):
        embeddings_by_layer[f'layer_{layer_idx}'] = layer_out.numpy()

    model.disable_capture()

    return embeddings_by_layer
