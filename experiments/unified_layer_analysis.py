"""
Unified Layer Activation Analysis
Replicates Shakespeare analysis methodology across all benchmarks

Analyzes:
- Shakespeare (natural language)
- ARC (abstract reasoning)
- MATH (mathematical reasoning)

For each benchmark, reports:
- Layer-wise activation patterns
- Dominant layer identification
- Sparsity evolution
- Hebbian strengthening patterns
"""

import json
import sys
from pathlib import Path
import numpy as np
import torch
from typing import Dict, List

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models.bdh_instrumented import InstrumentedBDH, BDHConfig

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# Configuration
BDH_CONFIG = BDHConfig(
    n_layer=6,
    n_embd=256,
    dropout=0.1,
    n_head=4,
    mlp_internal_dim_multiplier=128,
    vocab_size=256,
)
BLOCK_SIZE = 256
BATCH_SIZE = 32
NUM_ANALYSIS_BATCHES = 10

# Benchmark configurations
BENCHMARKS = {
    'shakespeare': {
        'name': 'Shakespeare (Natural Language)',
        'model_path': 'experiments/shakespeare_baseline/models/final_model.pt',
        'data_path': 'input.txt',  # In root directory
        'data_type': 'text',
    },
    'arc': {
        'name': 'ARC (Abstract Reasoning)',
        'model_path': 'experiments/arc_training/models/final_model.pt',  # Fixed path
        'data_path': 'training-datasets/arc/train.txt',
        'data_type': 'text',
    },
    'math_plastic_2k': {
        'name': 'MATH 2K Plastic (74%)',
        'model_path': 'experiments/math_competition/results_plastic_2k/final_model.pt',
        'data_path': 'training-datasets/MATH/train.txt',
        'data_type': 'text',
    },
    'math_convergence': {
        'name': 'MATH Convergence (74.3%)',
        'model_path': 'experiments/math_competition/results_convergence/best_model.pt',
        'data_path': 'training-datasets/MATH/train.txt',
        'data_type': 'text',
    },
}


def load_data(data_path: str, split='val'):
    """Load dataset and create batches"""
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(f"Data not found: {data_path}")

    data = np.memmap(str(data_path), dtype=np.uint8, mode='r')

    # Use last 10% for validation
    if split == 'val':
        data = data[int(0.9 * len(data)):]
    else:
        data = data[:int(0.9 * len(data))]

    return data


def get_batch(data, batch_size=BATCH_SIZE, block_size=BLOCK_SIZE):
    """Sample a batch from data"""
    if len(data) < block_size + 1:
        raise ValueError(f"Data too small ({len(data)} bytes) for block_size {block_size}")

    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([
        torch.from_numpy((data[i:i + block_size]).astype(np.int64))
        for i in ix
    ])
    y = torch.stack([
        torch.from_numpy((data[i + 1:i + 1 + block_size]).astype(np.int64))
        for i in ix
    ])

    return x.to(device), y.to(device)


def load_model(model_path: str) -> InstrumentedBDH:
    """Load trained model checkpoint"""
    model_path = Path(model_path)

    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}")

    print(f"  Loading model from {model_path}")
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)

    # Handle different checkpoint formats
    if 'model_state_dict' in checkpoint:
        state_dict = checkpoint['model_state_dict']
        step = checkpoint.get('step', checkpoint.get('iteration', 'unknown'))
    else:
        state_dict = checkpoint
        step = 'unknown'

    # Create instrumented model
    model = InstrumentedBDH(BDH_CONFIG).to(device)
    model.load_state_dict(state_dict)
    model.eval()

    print(f"  ✓ Loaded checkpoint (step: {step})")
    return model


def analyze_layer_activations(model: InstrumentedBDH, data, num_batches=NUM_ANALYSIS_BATCHES) -> Dict:
    """
    Analyze layer activation patterns using Shakespeare methodology

    Computes for each layer:
    - Sparsity (fraction of active neurons)
    - Mean activation
    - Max activation
    - Hebbian strengthening patterns
    """
    print(f"  Analyzing {num_batches} batches...")

    model.eval()
    model.enable_capture()

    all_stats = []

    with torch.no_grad():
        for batch_idx in range(num_batches):
            # Clear previous captures
            model.internals = {
                'x_sparse': [],
                'xy_sparse': [],
                'embeddings': [],
                'layer_outputs': [],
                'synapse_usage': [],
            }

            # Get batch and run forward pass
            try:
                x, y = get_batch(data)
                logits, loss = model(x, y)

                # Get sparsity stats (Shakespeare methodology)
                stats = model.get_sparsity_stats()
                stats['loss'] = loss.item()
                all_stats.append(stats)

            except Exception as e:
                print(f"  ⚠ Batch {batch_idx} failed: {e}")
                continue

    model.disable_capture()

    if not all_stats:
        raise ValueError("No batches successfully analyzed!")

    # Average across batches
    avg_stats = {}
    for key in all_stats[0].keys():
        values = [s[key] for s in all_stats]
        avg_stats[key] = float(np.mean(values))

    return avg_stats


def identify_dominant_layer(stats: Dict) -> tuple:
    """Identify which layer has strongest activation"""
    layer_activations = {}

    for key, value in stats.items():
        if key.startswith('layer_') and key.endswith('_max_activation'):
            layer_idx = int(key.split('_')[1])
            layer_activations[layer_idx] = value

    if not layer_activations:
        return None, None

    dominant_layer = max(layer_activations, key=layer_activations.get)
    max_activation = layer_activations[dominant_layer]

    return dominant_layer, max_activation


def format_layer_pattern(stats: Dict) -> str:
    """Format layer activation pattern like Shakespeare report"""
    output = []

    for layer_idx in range(BDH_CONFIG.n_layer):
        max_key = f'layer_{layer_idx}_max_activation'
        mean_key = f'layer_{layer_idx}_mean_activation'
        sparsity_key = f'layer_{layer_idx}_sparsity'

        if max_key in stats:
            max_act = stats[max_key]
            mean_act = stats.get(mean_key, 0)
            sparsity = stats.get(sparsity_key, 0)

            # Mark dominant layer
            marker = "  ← STRONGEST" if layer_idx == identify_dominant_layer(stats)[0] else ""

            output.append(
                f"Layer {layer_idx}: max={max_act:6.2f}, mean={mean_act:.4f}, "
                f"sparsity={sparsity:.3f}{marker}"
            )

    return "\n".join(output)


def analyze_benchmark(benchmark_name: str, config: Dict) -> Dict:
    """Run full analysis on a single benchmark"""
    print(f"\n{'='*80}")
    print(f"Analyzing: {config['name']}")
    print(f"{'='*80}")

    try:
        # Load model
        model = load_model(config['model_path'])

        # Load data
        print(f"  Loading data from {config['data_path']}")
        data = load_data(config['data_path'], split='val')
        print(f"  ✓ Loaded {len(data):,} bytes")

        # Run analysis
        stats = analyze_layer_activations(model, data)

        # Identify dominant layer
        dominant_layer, max_activation = identify_dominant_layer(stats)

        # Format results
        print(f"\n  Layer Activation Pattern:")
        print("  " + "-" * 60)
        pattern = format_layer_pattern(stats)
        for line in pattern.split('\n'):
            print(f"  {line}")

        print(f"\n  Dominant Layer: {dominant_layer} (max activation: {max_activation:.2f})")
        print(f"  Overall Sparsity: {stats.get('overall_sparsity', 0):.3f}")
        print(f"  Overall Mean Activation: {stats.get('overall_mean_activation', 0):.4f}")
        print(f"  Loss: {stats.get('loss', 0):.4f}")

        result = {
            'benchmark': benchmark_name,
            'name': config['name'],
            'stats': stats,
            'dominant_layer': int(dominant_layer) if dominant_layer is not None else None,
            'max_activation': float(max_activation) if max_activation is not None else None,
            'layer_pattern': pattern,
        }

        print(f"  ✓ Analysis complete")
        return result

    except Exception as e:
        print(f"  ✗ Analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return {
            'benchmark': benchmark_name,
            'name': config['name'],
            'error': str(e),
        }


def generate_comparative_report(results: List[Dict]):
    """Generate markdown report comparing all benchmarks"""

    report = """# Unified Layer Activation Analysis
## Comparative Analysis Across All Benchmarks

**Analysis Date**: 2025-10-31
**Methodology**: Shakespeare baseline (InstrumentedBDH.get_sparsity_stats)
**Batches Analyzed**: 10 per benchmark

---

## Executive Summary

"""

    # Summary table
    report += "| Benchmark | Dominant Layer | Max Activation | Overall Sparsity |\n"
    report += "|-----------|----------------|----------------|------------------|\n"

    for result in results:
        if 'error' in result:
            report += f"| {result['name']} | ERROR | - | - |\n"
        else:
            report += f"| {result['name']} | Layer {result['dominant_layer']} | "
            report += f"{result['max_activation']:.2f} | "
            report += f"{result['stats'].get('overall_sparsity', 0):.3f} |\n"

    report += "\n---\n\n"

    # Detailed results per benchmark
    for result in results:
        report += f"## {result['name']}\n\n"

        if 'error' in result:
            report += f"**ERROR**: {result['error']}\n\n"
            continue

        report += f"**Dominant Layer**: {result['dominant_layer']}\n"
        report += f"**Max Activation**: {result['max_activation']:.2f}\n"
        report += f"**Overall Sparsity**: {result['stats'].get('overall_sparsity', 0):.3f}\n"
        report += f"**Overall Mean Activation**: {result['stats'].get('overall_mean_activation', 0):.4f}\n\n"

        report += "### Layer Activation Pattern\n\n"
        report += "```\n"
        report += result['layer_pattern']
        report += "\n```\n\n"

        # Detailed statistics table
        report += "### Detailed Layer Statistics\n\n"
        report += "| Layer | Sparsity | Mean Activation | Max Activation | Hebbian Sparsity |\n"
        report += "|-------|----------|-----------------|----------------|------------------|\n"

        for layer_idx in range(BDH_CONFIG.n_layer):
            sparsity = result['stats'].get(f'layer_{layer_idx}_sparsity', 0)
            mean_act = result['stats'].get(f'layer_{layer_idx}_mean_activation', 0)
            max_act = result['stats'].get(f'layer_{layer_idx}_max_activation', 0)
            hebbian = result['stats'].get(f'layer_{layer_idx}_hebbian_sparsity', 0)

            report += f"| Layer {layer_idx} | {sparsity:.3f} | {mean_act:.4f} | {max_act:.2f} | {hebbian:.3f} |\n"

        report += "\n---\n\n"

    # Analysis and interpretation
    report += """## Interpretation

### Task Complexity and Layer Depth Hypothesis

The dominant layer analysis reveals how different tasks utilize the model's depth:

"""

    # Group by dominant layer
    layer_groups = {}
    for result in results:
        if 'error' not in result and result['dominant_layer'] is not None:
            layer = result['dominant_layer']
            if layer not in layer_groups:
                layer_groups[layer] = []
            layer_groups[layer].append(result['name'])

    for layer in sorted(layer_groups.keys()):
        report += f"**Layer {layer} Dominant**:\n"
        for name in layer_groups[layer]:
            report += f"- {name}\n"
        report += "\n"

    report += """
### Observations

1. **Layer 1 tasks** (shallow processing): Typically require pattern matching and simple transformations
2. **Layer 5 tasks** (deep processing): Require abstract reasoning and complex transformations
3. **Activation magnitude**: Higher max activation suggests more specialized feature detection

---

**Report generated by unified_layer_analysis.py**
"""

    return report


def main():
    print("="*80)
    print("UNIFIED LAYER ACTIVATION ANALYSIS")
    print("="*80)
    print(f"Configuration:")
    print(f"  Model: BDH (6 layers, 256 embd, 4 heads)")
    print(f"  Batch size: {BATCH_SIZE}")
    print(f"  Block size: {BLOCK_SIZE}")
    print(f"  Analysis batches: {NUM_ANALYSIS_BATCHES}")
    print(f"  Device: {device}")

    results = []

    # Analyze each benchmark
    for benchmark_name, config in BENCHMARKS.items():
        result = analyze_benchmark(benchmark_name, config)
        results.append(result)

    # Generate comparative report
    print(f"\n{'='*80}")
    print("GENERATING COMPARATIVE REPORT")
    print(f"{'='*80}")

    report = generate_comparative_report(results)

    # Save results
    output_dir = Path("experiments/unified_analysis")
    output_dir.mkdir(exist_ok=True)

    # Save JSON
    json_path = output_dir / "unified_layer_analysis.json"
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\n✓ Results saved to {json_path}")

    # Save markdown report
    report_path = output_dir / "UNIFIED_LAYER_ANALYSIS_REPORT.md"
    with open(report_path, 'w') as f:
        f.write(report)
    print(f"✓ Report saved to {report_path}")

    print(f"\n{'='*80}")
    print("ANALYSIS COMPLETE")
    print(f"{'='*80}")


if __name__ == "__main__":
    main()
