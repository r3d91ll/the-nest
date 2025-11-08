#!/usr/bin/env python3
"""Quick analysis: Control Layer 0 activations without constraint."""

import sys
import torch
import torch.nn.functional as F
import json
from pathlib import Path

# Add BDH root to path
sys.path.insert(0, str(Path(__file__).parent.parent.parent))

# Import Control's model (no top-k)
sys.path.insert(0, str(Path(__file__).parent / "BDH_Paper_85-Control" / "code"))
from bdh_topk import BDH, BDHConfig

def load_checkpoint(ckpt_path):
    """Load checkpoint and extract config."""
    ckpt = torch.load(ckpt_path, map_location='cpu')

    # Extract config
    config_dict = ckpt.get('config', {})
    if 'model' in config_dict:
        model_config = config_dict['model']
    else:
        model_config = config_dict

    # Filter to valid BDHConfig params
    valid_keys = ['n_layer', 'n_embd', 'n_head', 'vocab_size',
                  'mlp_internal_dim_multiplier', 'dropout', 'layer0_topk']
    filtered_config = {k: v for k, v in model_config.items() if k in valid_keys}

    config = BDHConfig(**filtered_config)

    # Handle torch.compile prefix
    state_dict = ckpt['model_state_dict']
    if any(k.startswith('_orig_mod.') for k in state_dict.keys()):
        state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}

    return config, state_dict

def analyze_layer0(model, config, primitives):
    """Analyze Layer 0 activations for primitives."""
    model.eval()

    C = config
    nh = C.n_head
    N = C.n_embd * C.mlp_internal_dim_multiplier // nh

    print(f"\nModel architecture:")
    print(f"  Layers: {C.n_layer}")
    print(f"  Embedding: {C.n_embd}")
    print(f"  Heads: {nh}")
    print(f"  Neurons per head: {N}")
    print(f"  Total Layer 0 neurons: {nh * N}")
    print(f"  Top-k constraint: {C.layer0_topk}")

    # Test with all primitives
    all_active_neurons = set()
    primitive_to_neuron_count = {}

    with torch.no_grad():
        for primitive in primitives:
            # Create test sequence of repeated primitive
            char_token = ord(primitive) % 256
            tokens = [char_token] * 64
            input_tensor = torch.tensor([tokens], dtype=torch.long)

            # Get Layer 0 activations
            x = model.embed(input_tensor).unsqueeze(1)  # B=1, nh=1, T=64, D
            x = model.ln(x)

            # Layer 0 encoder
            x_latent = x @ model.encoder  # B=1, nh, T, N
            x_sparse = F.relu(x_latent)

            # Count active neurons (threshold: > 0)
            # Flatten across batch and time: (B, nh, T, N) -> (B*T, nh*N)
            B, nh, T, N = x_sparse.shape
            x_flat = x_sparse.reshape(B * T, nh * N)

            # Neurons active in ANY timestep
            active_mask = (x_flat > 0).any(dim=0)  # (nh*N,)
            active_indices = torch.where(active_mask)[0].tolist()

            primitive_to_neuron_count[primitive] = len(active_indices)
            all_active_neurons.update(active_indices)

    print(f"\n{'='*60}")
    print("LAYER 0 ANALYSIS (NO CONSTRAINT)")
    print(f"{'='*60}")
    print(f"Total unique active neurons: {len(all_active_neurons)} / {nh * N}")
    print(f"Utilization: {len(all_active_neurons) / (nh * N) * 100:.1f}%")
    print(f"\nNeurons per primitive (stats):")
    counts = list(primitive_to_neuron_count.values())
    print(f"  Mean: {sum(counts) / len(counts):.1f}")
    print(f"  Min: {min(counts)}")
    print(f"  Max: {max(counts)}")
    print(f"\nFirst 10 primitives:")
    for i, (prim, count) in enumerate(list(primitive_to_neuron_count.items())[:10]):
        print(f"  '{prim}': {count} neurons")

    return len(all_active_neurons)

def main():
    # Load primitives
    primitives_file = Path(__file__).parent.parent / "CORE_85_PRIMITIVES.txt"
    with open(primitives_file) as f:
        primitives = [line.strip() for line in f if line.strip()]

    print(f"Loaded {len(primitives)} primitives")

    # Load checkpoint
    ckpt_path = Path(__file__).parent / "BDH_Paper_85-Control" / "runs" / "20251108_121235" / "checkpoints" / "iter_015000.pt"
    print(f"\nLoading checkpoint: {ckpt_path}")

    config, state_dict = load_checkpoint(ckpt_path)

    # Create model
    model = BDH(config)
    model.load_state_dict(state_dict)
    model.eval()

    # Analyze
    active_count = analyze_layer0(model, config, primitives)

    print(f"\n{'='*60}")
    print(f"RESULT: {active_count} neurons active at Layer 0")
    print(f"Primitives: {len(primitives)}")
    print(f"Ratio: {active_count / len(primitives):.2f} neurons per primitive")
    print(f"{'='*60}")

if __name__ == '__main__':
    main()
