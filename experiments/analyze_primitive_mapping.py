#!/usr/bin/env python3
"""
Analyze primitive-to-neuron mapping in Layer 0.

Tests each of the 85 primitives individually to see which Layer 0 neurons
activate for each primitive. Ideally we'd see 1 neuron per primitive for
maximum dimensional capacity.
"""

import sys
from pathlib import Path
from collections import defaultdict

import torch
import torch.nn.functional as F

# Add experiment code paths
BDH_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(BDH_ROOT))
sys.path.insert(0, str(BDH_ROOT / "experiments/BDH_Paper_85-L0/code"))

from bdh_topk import BDH, BDHConfig
from topk_constraint import apply_topk_constraint


def load_model(checkpoint_path):
    """Load model from checkpoint."""
    ckpt = torch.load(checkpoint_path, map_location='cpu')

    config_dict = ckpt['config']
    if 'model' in config_dict:
        model_config = config_dict['model']
    else:
        model_config = config_dict

    valid_keys = ['n_layer', 'n_embd', 'n_head', 'vocab_size',
                  'mlp_internal_dim_multiplier', 'dropout', 'layer0_topk']
    filtered_config = {k: v for k, v in model_config.items() if k in valid_keys}

    config = BDHConfig(**filtered_config)
    model = BDH(config)

    # Handle torch.compile checkpoint
    state_dict = ckpt['model_state_dict']
    if any(k.startswith('_orig_mod.') for k in state_dict.keys()):
        state_dict = {k.replace('_orig_mod.', ''): v for k, v in state_dict.items()}

    model.load_state_dict(state_dict)
    model.eval()

    return model, config


def get_layer0_neurons_for_input(model, config, input_tensor):
    """
    Get Layer 0 neuron activations for a specific input.

    Returns:
        active_neurons: List of (neuron_idx, activation_value) tuples for neurons that fired
    """
    model.eval()

    with torch.no_grad():
        C = config
        B, T = input_tensor.size()
        nh = C.n_head
        N = C.n_embd * C.mlp_internal_dim_multiplier // nh

        # Forward through embedding + Layer 0 encoder
        x = model.embed(input_tensor).unsqueeze(1)  # B, 1, T, D
        x = model.ln(x)

        x_latent = x @ model.encoder  # B, nh, T, N
        x_sparse = F.relu(x_latent)

        # Apply constraint
        if hasattr(C, 'layer0_topk') and C.layer0_topk is not None:
            x_sparse = apply_topk_constraint(x_sparse, k=C.layer0_topk)

        # Get activations per neuron (average across batch, heads, time)
        # Shape: B, nh, T, N -> average to N
        neuron_activations = x_sparse.mean(dim=(0, 1, 2))  # N

        # Get active neurons (non-zero)
        active_mask = neuron_activations > 0
        active_indices = torch.where(active_mask)[0].tolist()
        active_values = neuron_activations[active_mask].tolist()

        return list(zip(active_indices, active_values))


def main():
    """Analyze primitive-to-neuron mapping."""

    print("=" * 80)
    print("PRIMITIVE-TO-NEURON MAPPING ANALYSIS")
    print("=" * 80)
    print()

    # Load the 85 primitives
    primitives_file = Path("CORE_85_PRIMITIVES.txt")

    if not primitives_file.exists():
        print(f"❌ Primitives file not found: {primitives_file}")
        print("   Cannot perform primitive mapping analysis")
        return

    with open(primitives_file, 'r') as f:
        primitives_text = f.read().strip()

    # Each character is a primitive
    primitives = list(primitives_text)

    print(f"✅ Loaded {len(primitives)} primitives from {primitives_file}")
    print()
    print("Sample primitives:")
    for i, p in enumerate(primitives[:10]):
        print(f"  {i+1:2d}. {p}")
    if len(primitives) > 10:
        print(f"  ... ({len(primitives) - 10} more)")
    print()

    # Load L0 bottleneck checkpoint
    ckpt_path = Path("experiments/BDH_Paper_85-L0/runs/20251108_121244/checkpoints/iter_015000.pt")

    print("=" * 80)
    print("Loading BDH_Paper_85-L0 checkpoint (15K iterations)")
    print("=" * 80)
    print()

    model, config = load_model(ckpt_path)

    print(f"Model: {config.n_layer} layers × {config.n_embd}D × {config.n_head} heads")
    if hasattr(config, 'layer0_topk'):
        print(f"Layer 0 constraint: top-{config.layer0_topk} neurons")
    print()

    # Analyze each primitive
    print("=" * 80)
    print("ANALYZING NEURON ACTIVATIONS FOR EACH PRIMITIVE")
    print("=" * 80)
    print()

    primitive_to_neurons = {}
    neuron_to_primitives = defaultdict(list)

    for i, primitive in enumerate(primitives):
        # Convert single character primitive to token
        # Repeat the character to fill context (model needs sequences)
        char_token = ord(primitive) % 256

        # Create sequence of repeated character (T=64)
        T = 64
        tokens = [char_token] * T

        input_tensor = torch.tensor([tokens], dtype=torch.long)  # B=1, T=64

        # Get active neurons
        active_neurons = get_layer0_neurons_for_input(model, config, input_tensor)

        primitive_to_neurons[primitive] = active_neurons

        for neuron_idx, activation in active_neurons:
            neuron_to_primitives[neuron_idx].append((primitive, activation))

        # Progress indicator
        if (i + 1) % 20 == 0:
            print(f"  Analyzed {i+1}/{len(primitives)} primitives...")

    # Analysis
    print("Primitive → Neuron Mapping:")
    print("-" * 80)
    print()

    # Count how many neurons each primitive activates
    neuron_counts = [len(neurons) for neurons in primitive_to_neurons.values()]

    print(f"Total primitives analyzed: {len(primitives)}")
    print(f"Neurons activated per primitive:")
    print(f"  Mean: {sum(neuron_counts) / len(neuron_counts):.2f}")
    print(f"  Min:  {min(neuron_counts)}")
    print(f"  Max:  {max(neuron_counts)}")
    print()

    # Show distribution
    from collections import Counter
    neuron_count_dist = Counter(neuron_counts)
    print("Distribution of neuron counts:")
    for count in sorted(neuron_count_dist.keys()):
        num_primitives = neuron_count_dist[count]
        print(f"  {count} neurons: {num_primitives} primitives")
    print()

    # Show sample primitive → neuron mappings
    print("Sample Primitive → Neuron Mappings:")
    print("-" * 80)
    for i, (primitive, neurons) in enumerate(list(primitive_to_neurons.items())[:15]):
        neuron_str = ", ".join([f"N{idx}({val:.2f})" for idx, val in neurons[:5]])
        if len(neurons) > 5:
            neuron_str += f", ... ({len(neurons)} total)"
        print(f"{i+1:2d}. '{primitive[:40]}' → {neuron_str}")
    print()

    # Neuron → Primitive mapping
    print("=" * 80)
    print("NEURON → PRIMITIVE MAPPING (Reverse)")
    print("=" * 80)
    print()

    total_neurons_used = len(neuron_to_primitives)
    total_neurons_available = config.n_embd * config.mlp_internal_dim_multiplier // config.n_head

    print(f"Total neurons used: {total_neurons_used} / {total_neurons_available} ({100*total_neurons_used/total_neurons_available:.2f}%)")
    print()

    # Count how many primitives each neuron responds to
    primitives_per_neuron = [len(prims) for prims in neuron_to_primitives.values()]

    print(f"Primitives per neuron:")
    print(f"  Mean: {sum(primitives_per_neuron) / len(primitives_per_neuron):.2f}")
    print(f"  Min:  {min(primitives_per_neuron)}")
    print(f"  Max:  {max(primitives_per_neuron)}")
    print()

    # Distribution
    prim_per_neuron_dist = Counter(primitives_per_neuron)
    print("Distribution of primitive counts:")
    for count in sorted(prim_per_neuron_dist.keys()):
        num_neurons = prim_per_neuron_dist[count]
        print(f"  {count} primitives: {num_neurons} neurons")
    print()

    # Show neurons that are HIGHLY SPECIFIC (respond to few primitives)
    specific_neurons = [(n, prims) for n, prims in neuron_to_primitives.items() if len(prims) <= 3]
    specific_neurons.sort(key=lambda x: len(x[1]))

    print(f"Highly Specific Neurons (≤3 primitives): {len(specific_neurons)} neurons")
    print("-" * 80)
    for neuron_idx, primitives_list in specific_neurons[:20]:
        prim_str = ", ".join([f"'{p[:20]}'({a:.2f})" for p, a in primitives_list])
        print(f"  Neuron {neuron_idx:4d}: {prim_str}")
    print()

    # Show neurons that are HIGHLY PROMISCUOUS (respond to many primitives)
    promiscuous_neurons = [(n, prims) for n, prims in neuron_to_primitives.items() if len(prims) >= 50]
    promiscuous_neurons.sort(key=lambda x: len(x[1]), reverse=True)

    print(f"Highly Promiscuous Neurons (≥50 primitives): {len(promiscuous_neurons)} neurons")
    print("-" * 80)
    for neuron_idx, primitives_list in promiscuous_neurons[:20]:
        top_prims = sorted(primitives_list, key=lambda x: x[1], reverse=True)[:3]
        prim_str = ", ".join([f"'{p[:20]}'({a:.2f})" for p, a in top_prims])
        print(f"  Neuron {neuron_idx:4d} ({len(primitives_list)} prims): {prim_str} ...")
    print()

    # IDEAL vs ACTUAL
    print("=" * 80)
    print("HYPOTHESIS TEST: ONE NEURON PER PRIMITIVE")
    print("=" * 80)
    print()

    print("IDEAL (your hypothesis):")
    print(f"  - {len(primitives)} primitives → {len(primitives)} neurons")
    print(f"  - Each primitive activates EXACTLY 1 neuron")
    print(f"  - Each neuron responds to EXACTLY 1 primitive")
    print(f"  - Maximum dimensional capacity: {len(primitives)}D")
    print()

    print("ACTUAL (measured):")
    print(f"  - {len(primitives)} primitives → {total_neurons_used} neurons used")
    print(f"  - Neurons per primitive: {sum(neuron_counts) / len(neuron_counts):.2f} (mean)")
    print(f"  - Primitives per neuron: {sum(primitives_per_neuron) / len(primitives_per_neuron):.2f} (mean)")
    print()

    # Check for 1:1 mapping
    one_to_one_primitives = sum(1 for count in neuron_counts if count == 1)
    one_to_one_neurons = sum(1 for count in primitives_per_neuron if count == 1)

    print("1:1 Mapping Statistics:")
    print(f"  Primitives with exactly 1 neuron: {one_to_one_primitives}/{len(primitives)} ({100*one_to_one_primitives/len(primitives):.1f}%)")
    print(f"  Neurons with exactly 1 primitive: {one_to_one_neurons}/{total_neurons_used} ({100*one_to_one_neurons/total_neurons_used:.1f}%)")
    print()

    if one_to_one_primitives == len(primitives) and one_to_one_neurons == total_neurons_used:
        print("✅ HYPOTHESIS CONFIRMED: Perfect 1:1 primitive-to-neuron mapping!")
    elif one_to_one_primitives > len(primitives) * 0.8:
        print("⚠️  PARTIAL CONFIRMATION: Mostly 1:1 mapping, but with some overlap")
    else:
        print("❌ HYPOTHESIS REJECTED: Significant many-to-many mapping")
        print()
        print("Possible explanations:")
        print("  1. Model hasn't learned clean primitive decomposition yet")
        print("  2. Primitives are not orthogonal (some share features)")
        print("  3. Top-k constraint is not tight enough (k=85 vs 85 primitives)")
        print("  4. Need more training iterations to converge to sparse solution")

    print()
    print("=" * 80)
    print("RECOMMENDATIONS")
    print("=" * 80)
    print()

    if one_to_one_primitives < len(primitives) * 0.5:
        print("The model has NOT learned a clean 1:1 primitive mapping.")
        print()
        print("Next steps:")
        print("  1. Train longer to see if mapping becomes more sparse")
        print("  2. Reduce top-k to exactly 85 (currently may be distributed across heads)")
        print("  3. Add sparsity penalty to loss function")
        print("  4. Check if primitives are truly orthogonal in the dataset")
    else:
        print("The model shows promising primitive specialization!")
        print()
        print("Next steps:")
        print("  1. Visualize neuron embeddings to see if they cluster by primitive")
        print("  2. Test generalization on novel combinations of primitives")
        print("  3. Analyze if specific neurons correspond to specific primitive types")


if __name__ == '__main__':
    main()
