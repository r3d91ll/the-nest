"""
Memory-Optimized Layer-wise Activation Analysis for MATH Competition Models

Fixes OOM issues by:
1. Computing statistics online (no storing full activation tensors)
2. Using Welford's algorithm for running mean/std
3. Processing batches incrementally
"""

import os
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm
from collections import defaultdict

from src.models.bdh_instrumented import InstrumentedBDH, BDHConfig

# Configuration
BDH_CONFIG = BDHConfig(n_layer=6, n_embd=256, dropout=0.1, n_head=4, mlp_internal_dim_multiplier=128, vocab_size=256)
BLOCK_SIZE = 256
BATCH_SIZE = 32
NUM_BATCHES_TO_ANALYZE = 100

# Models to analyze
MODELS = {
    '2k_plastic': {
        'path': 'experiments/math_competition/results_plastic_2k/final_model.pt',
        'gpu': 1,
        'description': '2K Plastic (74% baseline)',
    },
    '2k_reward': {
        'path': 'experiments/math_competition/results_plastic_2k_test_reward/checkpoint_final.pt',
        'gpu': 1,
        'description': '2K + Reward (84.7% - OPTIMAL)',
        'fallback': 'experiments/math_competition/results_plastic_2k/final_model.pt',
    },
    'convergence_reward': {
        'path': 'experiments/math_competition/results_convergence_test_reward/checkpoint_final.pt',
        'gpu': 0,
        'description': 'Convergence + Reward (84.3%)',
        'fallback': 'experiments/math_competition/results_convergence/best_model.pt',
    },
}

# Output directory
output_dir = Path("experiments/math_competition/layer_analysis")
output_dir.mkdir(exist_ok=True)

print("=" * 80)
print("MATH Competition Layer Activation Analysis (Memory-Optimized)")
print("=" * 80)
print()
print("Hypothesis: Primitives form 1 layer below the activation layer")
print()
print("Models to analyze:")
for name, config in MODELS.items():
    print(f"  - {name}: {config['description']}")
print()

# Load test data
test_data_path = Path("training-datasets/MATH/train.txt")
print(f"Loading test data from {test_data_path}...")
data = np.memmap(str(test_data_path), dtype=np.uint8, mode="r")
test_data = data[int(0.9 * len(data)):]
print(f"✓ Loaded {len(test_data)} bytes of test data")
print()

def get_sequential_batch(start_idx, batch_size=BATCH_SIZE):
    """Get sequential batch from test data"""
    max_start = len(test_data) - BLOCK_SIZE - 1
    indices = []
    for i in range(batch_size):
        idx = (start_idx + i * (BLOCK_SIZE + 1)) % max_start
        indices.append(idx)

    x = torch.stack([torch.from_numpy((test_data[i : i + BLOCK_SIZE]).astype(np.int64)) for i in indices])
    y = torch.stack([torch.from_numpy((test_data[i + 1 : i + 1 + BLOCK_SIZE]).astype(np.int64)) for i in indices])
    return x, y


# Removed OnlineStats class - using vectorized NumPy operations instead


def analyze_model_layers(model_name, model_config):
    """Analyze layer activations for a given model using online statistics"""
    print(f"\n{'='*80}")
    print(f"Analyzing: {model_name} - {model_config['description']}")
    print(f"{'='*80}\n")

    # Setup device
    gpu_id = model_config['gpu']
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    device = torch.device("cuda")
    dtype = "bfloat16" if torch.cuda.is_bf16_supported() else "float16"
    ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
    ctx = torch.amp.autocast(device_type="cuda", dtype=ptdtype)

    # Load model
    model_path = Path(model_config['path'])
    if not model_path.exists() and 'fallback' in model_config:
        print(f"⚠ Checkpoint not found, loading fallback model")
        model_path = Path(model_config['fallback'])

    print(f"Loading model from {model_path}...")
    checkpoint = torch.load(model_path, weights_only=False)
    model = InstrumentedBDH(BDH_CONFIG).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"✓ Model loaded (step {checkpoint['step']})")

    # Initialize statistics per layer (store batch-level stats, compute final stats at end)
    layer_stats = defaultdict(lambda: {
        'activation_values': [],  # Store batch mean/max/std for final aggregation
        'neuron_firing_counts': defaultdict(int),  # How many times each neuron fires
        'sparsity_values': [],  # Sparsity per batch
        'neuron_activity_sum': None,  # Running sum for neuron activity
        'neuron_activity_count': 0,  # Count for averaging
    })

    # Use model's built-in instrumentation
    print("Enabling internal state capture...")
    model.enable_capture()

    # Run inference to collect activations
    print(f"\nCollecting activations from {NUM_BATCHES_TO_ANALYZE} batches...")
    with torch.no_grad():
        for batch_idx in tqdm(range(NUM_BATCHES_TO_ANALYZE), desc=f"Analyzing {model_name}"):
            start_idx = batch_idx * BATCH_SIZE * (BLOCK_SIZE + 1)
            x, y = get_sequential_batch(start_idx)
            x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)

            with ctx:
                logits, loss = model(x, y)

            # Process captured activations for this batch
            for layer_idx in range(BDH_CONFIG.n_layer):
                x_sparse = model.internals['x_sparse'][layer_idx]  # (B, nh, T, N)

                # Compute sparsity
                threshold = 0.01
                sparsity = (x_sparse.abs() < threshold).float().mean().item()
                layer_stats[layer_idx]['sparsity_values'].append(sparsity)

                # Compute batch activation statistics using vectorized NumPy operations (FAST!)
                abs_activations = x_sparse.abs()
                act_np = abs_activations.float().cpu().numpy()  # Convert to float32 NumPy array

                # Store batch-level statistics (mean, max, std)
                batch_stats = {
                    'mean': float(np.mean(act_np)),
                    'max': float(np.max(act_np)),
                    'std': float(np.std(act_np)),
                }
                layer_stats[layer_idx]['activation_values'].append(batch_stats)

                # Track neuron activity (per-head activity)
                neuron_activity = abs_activations.mean(dim=(0, 2, 3))  # (nh,)

                # Initialize neuron_activity_sum on first batch
                if layer_stats[layer_idx]['neuron_activity_sum'] is None:
                    layer_stats[layer_idx]['neuron_activity_sum'] = torch.zeros_like(neuron_activity)

                layer_stats[layer_idx]['neuron_activity_sum'] += neuron_activity.cpu()
                layer_stats[layer_idx]['neuron_activity_count'] += 1

                # Track top neurons for this batch
                top_k = min(20, len(neuron_activity))
                top_indices = torch.topk(neuron_activity, k=top_k).indices.cpu().numpy()
                for neuron_idx in top_indices:
                    layer_stats[layer_idx]['neuron_firing_counts'][int(neuron_idx)] += 1

            # Clear internals to save memory
            model.internals = {
                'x_sparse': [],
                'xy_sparse': [],
                'embeddings': [],
                'layer_outputs': [],
                'synapse_usage': [],
            }

            # Force garbage collection every 10 batches
            if batch_idx % 10 == 0:
                torch.cuda.empty_cache()

    model.disable_capture()

    # Analyze results
    print("\n" + "="*80)
    print("ANALYSIS RESULTS")
    print("="*80 + "\n")

    results = {
        'model': model_name,
        'description': model_config['description'],
        'layers': {},
    }

    for layer_idx in range(BDH_CONFIG.n_layer):
        stats = layer_stats[layer_idx]

        # Compute average sparsity
        avg_sparsity = np.mean(stats['sparsity_values'])

        # Aggregate activation statistics from batch-level stats
        batch_means = [b['mean'] for b in stats['activation_values']]
        batch_maxs = [b['max'] for b in stats['activation_values']]
        batch_stds = [b['std'] for b in stats['activation_values']]

        mean_activation = np.mean(batch_means)
        max_activation = np.max(batch_maxs)
        std_activation = np.sqrt(np.mean([s**2 for s in batch_stds]))  # RMS of batch stds

        # Find most frequently firing neurons
        neuron_counts = stats['neuron_firing_counts']
        top_neurons = sorted(neuron_counts.items(), key=lambda x: x[1], reverse=True)[:20]

        # Compute neuron concentration
        avg_neuron_activity = stats['neuron_activity_sum'] / stats['neuron_activity_count']
        neuron_activity_std = avg_neuron_activity.std().item()
        neuron_activity_max = avg_neuron_activity.max().item()
        neuron_activity_mean = avg_neuron_activity.mean().item()
        concentration = neuron_activity_max / (neuron_activity_mean + 1e-8)

        layer_result = {
            'sparsity': float(avg_sparsity),
            'mean_activation': float(mean_activation),
            'max_activation': float(max_activation),
            'std_activation': float(std_activation),
            'neuron_concentration': float(concentration),
            'neuron_activity_std': float(neuron_activity_std),
            'top_neurons': [(int(n), int(c)) for n, c in top_neurons],
            'num_active_neurons': len(neuron_counts),
        }

        results['layers'][f'layer_{layer_idx}'] = layer_result

        print(f"Layer {layer_idx}:")
        print(f"  Sparsity: {avg_sparsity:.3f} (higher = more sparse)")
        print(f"  Mean activation: {mean_activation:.4f}")
        print(f"  Neuron concentration: {concentration:.2f}x (higher = more specialized)")
        print(f"  Active neurons: {len(neuron_counts)}/{BDH_CONFIG.n_head}")
        print(f"  Top 5 neurons: {[n for n, c in top_neurons[:5]]}")
        print()

    # Identify primitive layer (hypothesis: 1 below most active)
    activations_by_layer = [results['layers'][f'layer_{i}']['mean_activation'] for i in range(BDH_CONFIG.n_layer)]
    most_active_layer = int(np.argmax(activations_by_layer))
    hypothesized_primitive_layer = max(0, most_active_layer - 1)

    print("="*80)
    print("HYPOTHESIS TEST: Primitives 1 Layer Below Activation")
    print("="*80)
    print(f"Most active layer: Layer {most_active_layer} (mean act: {activations_by_layer[most_active_layer]:.4f})")
    print(f"Hypothesized primitive layer: Layer {hypothesized_primitive_layer}")

    primitive_concentration = results['layers'][f'layer_{hypothesized_primitive_layer}']['neuron_concentration']
    activation_concentration = results['layers'][f'layer_{most_active_layer}']['neuron_concentration']

    print(f"\nPrimitive layer concentration: {primitive_concentration:.2f}x")
    print(f"Activation layer concentration: {activation_concentration:.2f}x")

    if primitive_concentration > activation_concentration:
        print("✓ SUPPORTS HYPOTHESIS: Primitive layer shows higher neuron specialization")
    else:
        print("✗ CONTRADICTS HYPOTHESIS: Activation layer more specialized")

    results['hypothesis_test'] = {
        'most_active_layer': int(most_active_layer),
        'hypothesized_primitive_layer': int(hypothesized_primitive_layer),
        'primitive_concentration': float(primitive_concentration),
        'activation_concentration': float(activation_concentration),
        'supports_hypothesis': primitive_concentration > activation_concentration,
    }

    # Save results
    output_file = output_dir / f"{model_name}_layer_analysis.json"
    with open(output_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to {output_file}")

    return results

# Analyze all models
all_results = {}
for model_name, model_config in MODELS.items():
    try:
        results = analyze_model_layers(model_name, model_config)
        all_results[model_name] = results
    except Exception as e:
        print(f"\n✗ Error analyzing {model_name}: {e}")
        import traceback
        traceback.print_exc()
        continue

# Comparative analysis
print("\n" + "="*80)
print("COMPARATIVE ANALYSIS")
print("="*80 + "\n")

print("Layer Activation Patterns Across Models:")
print()
print(f"{'Layer':<10} {'2K Plastic':<15} {'2K + Reward':<15} {'Conv + Reward':<15}")
print("-" * 60)

for layer_idx in range(BDH_CONFIG.n_layer):
    row = [f"Layer {layer_idx}"]
    for model_name in ['2k_plastic', '2k_reward', 'convergence_reward']:
        if model_name in all_results:
            mean_act = all_results[model_name]['layers'][f'layer_{layer_idx}']['mean_activation']
            row.append(f"{mean_act:.4f}")
        else:
            row.append("N/A")
    print(f"{row[0]:<10} {row[1]:<15} {row[2]:<15} {row[3]:<15}")

print("\n" + "="*80)
print("SUMMARY")
print("="*80 + "\n")

summary = {
    'analysis_date': '2025-10-31',
    'hypothesis': 'Primitives form 1 layer below activation layer',
    'models_analyzed': list(all_results.keys()),
    'results': all_results,
}

summary_file = output_dir / "summary.json"
with open(summary_file, 'w') as f:
    json.dump(summary, f, indent=2)

print(f"✓ Complete analysis saved to {summary_file}")
print()
print("Key findings:")
for model_name, results in all_results.items():
    hyp_test = results['hypothesis_test']
    status = "✓ SUPPORTS" if hyp_test['supports_hypothesis'] else "✗ CONTRADICTS"
    print(f"  {model_name}: {status} hypothesis")
    print(f"    Most active: Layer {hyp_test['most_active_layer']}")
    print(f"    Primitive layer: Layer {hyp_test['hypothesized_primitive_layer']}")
    print(f"    Primitive concentration: {hyp_test['primitive_concentration']:.2f}x")
    print()
