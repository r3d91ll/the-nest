#!/usr/bin/env python3
"""
Validation with Live 3D Visualization

Runs comprehensive validation benchmarks while providing real-time
3D visualization of model activations on a separate GPU.

Usage:
    python validate_with_viz.py --baseline baseline.pt --finetuned finetuned.pt --viz-gpu 2

This will:
- Run validation benchmarks on default GPU (cuda:0)
- Launch live visualization server accessible at http://localhost:8050
- Visualization model runs on specified GPU (cuda:1 or cuda:2)
- Real-time activation monitoring during benchmark evaluation
"""

import os
import sys
import json
import argparse
import threading
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from collections import defaultdict

# Add parent directories to path
sys.path.insert(0, os.path.abspath('../../..'))
sys.path.insert(0, os.path.abspath('.'))

from bdh import BDHConfig
from src.models.bdh_instrumented import InstrumentedBDH

# Optional visualization dependencies
try:
    import plotly.graph_objects as go
    import dash
    from dash import dcc, html, Input, Output, State
    import dash_bootstrap_components as dbc
    DASH_AVAILABLE = True
except ImportError:
    DASH_AVAILABLE = False
    print("⚠️  Dash/Plotly not available - visualization disabled")
    print("   Install with: pip install dash plotly dash-bootstrap-components")

# Data paths
DATA_DIR = Path(__file__).parent.parent / "data" / "processed"

# Validation benchmarks
VALIDATION_BENCHMARKS = {
    'humaneval': 'Code generation (MBPP transfer)',
    'prontoqa': 'Logic reasoning (Logic/LSAT transfer)',
    'hellaswag': 'Common sense reasoning',
    'mmlu': 'General knowledge (57 subjects)',
    'winogrande': 'Pronoun resolution',
}

# Global state for visualization
VIZ_STATE = {
    'current_model': None,
    'current_benchmark': None,
    'current_text': "",
    'activations': {},
    'lock': threading.Lock()
}


def load_model_for_device(checkpoint_path: str, device: torch.device) -> InstrumentedBDH:
    """Load model onto specified device"""
    print(f"Loading model from {checkpoint_path} onto {device}...")

    # Hardcoded config (same for all BDH models)
    config = BDHConfig(
        vocab_size=256,
        n_embd=256,
        n_layer=6,
        n_head=4,
    )

    model = InstrumentedBDH(config)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    iteration = checkpoint.get('iteration', 'unknown')
    print(f"✓ Model loaded on {device} (iteration {iteration})")
    return model, config


def load_benchmark_text(benchmark_name: str) -> str:
    """Load benchmark text file"""
    filepath = DATA_DIR / benchmark_name / "test.txt"
    with open(filepath, 'r') as f:
        text = f.read()
    num_problems = text.count("=== Problem")
    print(f"  {benchmark_name}: {num_problems} problems")
    return text


def get_batch_from_text(text: str, batch_size: int, block_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Sample random batch from text using UTF-8 encoding"""
    x_list, y_list = [], []
    tokens = list(text.encode('utf-8', errors='ignore'))

    if len(tokens) < block_size + 1:
        tokens.extend([0] * (block_size + 1 - len(tokens)))

    for _ in range(batch_size):
        max_start = len(tokens) - block_size - 1
        start = 0 if max_start <= 0 else torch.randint(0, max_start, (1,)).item()
        x_list.append(tokens[start:start + block_size])
        y_list.append(tokens[start + 1:start + block_size + 1])

    return torch.tensor(x_list, dtype=torch.long), torch.tensor(y_list, dtype=torch.long)


def calculate_accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    """Calculate per-token accuracy"""
    predictions = logits.argmax(dim=-1)
    correct = (predictions == targets).float()
    return correct.mean().item()


def analyze_layer_activations(model: InstrumentedBDH, x: torch.Tensor, y: torch.Tensor) -> Tuple[Dict, torch.Tensor, torch.Tensor]:
    """Analyze layer activation patterns"""
    model.enable_capture()
    model.internals = {
        'x_sparse': [],
        'xy_sparse': [],
        'embeddings': [],
        'layer_outputs': [],
        'synapse_usage': [],
    }

    logits, loss = model(x, y)

    layer_stats = {}
    for layer_idx, layer_output in enumerate(model.internals['layer_outputs']):
        abs_activations = layer_output.abs()
        layer_stats[f'layer_{layer_idx}'] = {
            'mean': abs_activations.mean().item(),
            'max': abs_activations.max().item(),
            'sparsity': (abs_activations < 0.01).float().mean().item(),
        }

    # Store for visualization
    with VIZ_STATE['lock']:
        VIZ_STATE['activations'] = model.internals.copy()

    model.disable_capture()
    return layer_stats, logits, loss


def evaluate_benchmark(
    model: InstrumentedBDH,
    benchmark_text: str,
    benchmark_name: str,
    batch_size: int = 16,
    block_size: int = 256,
    num_batches: int = 100
) -> Dict:
    """Evaluate model on validation benchmark"""
    model.eval()

    # Update visualization state
    with VIZ_STATE['lock']:
        VIZ_STATE['current_benchmark'] = benchmark_name

    total_loss = 0.0
    total_accuracy = 0.0
    layer_activations = []

    print(f"\n{'='*70}")
    print(f"Evaluating {benchmark_name}")
    print(f"{'='*70}")

    with torch.no_grad():
        for i in range(num_batches):
            x, y = get_batch_from_text(benchmark_text, batch_size, block_size)
            x, y = x.to(model.device if hasattr(model, 'device') else next(model.parameters()).device), \
                   y.to(model.device if hasattr(model, 'device') else next(model.parameters()).device)

            # Get sample text for visualization
            if i == 0:
                sample_text = benchmark_text[:256]
                with VIZ_STATE['lock']:
                    VIZ_STATE['current_text'] = sample_text

            layer_stats, logits, loss = analyze_layer_activations(model, x, y)
            accuracy = calculate_accuracy(logits, y)

            total_loss += loss.item()
            total_accuracy += accuracy
            layer_activations.append(layer_stats)

            if (i + 1) % 20 == 0:
                print(f"  Batch {i+1}/{num_batches}: loss={loss.item():.4f}, accuracy={accuracy:.4f}")

    # Calculate averages
    avg_loss = total_loss / num_batches
    avg_accuracy = total_accuracy / num_batches

    avg_layer_stats = {}
    num_layers = len(layer_activations[0])
    for layer_idx in range(num_layers):
        layer_key = f'layer_{layer_idx}'
        avg_layer_stats[layer_key] = {
            'mean': sum(s[layer_key]['mean'] for s in layer_activations) / len(layer_activations),
            'max': max(s[layer_key]['max'] for s in layer_activations),
            'sparsity': sum(s[layer_key]['sparsity'] for s in layer_activations) / len(layer_activations),
        }

    dominant_layer = max(range(num_layers), key=lambda i: avg_layer_stats[f'layer_{i}']['max'])

    print(f"✓ {benchmark_name}: accuracy={avg_accuracy:.4f}, dominant_layer=L{dominant_layer}")

    return {
        'accuracy': avg_accuracy,
        'loss': avg_loss,
        'layer_activations': avg_layer_stats,
        'dominant_layer': dominant_layer,
    }


def run_validation_suite(
    baseline_checkpoint: str,
    finetuned_checkpoint: str,
    eval_device: str = 'cuda:0',
    num_batches: int = 100,
    output_dir: str = None
) -> Dict:
    """Run comprehensive validation suite"""
    print("=" * 70)
    print("COMPREHENSIVE VALIDATION SUITE")
    print("=" * 70)
    print(f"\nEvaluation device: {eval_device}")
    print(f"Baseline: {baseline_checkpoint}")
    print(f"Fine-tuned: {finetuned_checkpoint}\n")

    device = torch.device(eval_device if torch.cuda.is_available() else 'cpu')

    # Load models
    print("\nLoading models...")
    baseline_model, _ = load_model_for_device(baseline_checkpoint, device)
    finetuned_model, _ = load_model_for_device(finetuned_checkpoint, device)

    # Load benchmarks
    print("\nLoading benchmarks...")
    benchmark_texts = {}
    for name in VALIDATION_BENCHMARKS.keys():
        benchmark_texts[name] = load_benchmark_text(name)

    # Evaluate baseline
    print("\n" + "=" * 70)
    print("EVALUATING BASELINE MODEL")
    print("=" * 70)
    with VIZ_STATE['lock']:
        VIZ_STATE['current_model'] = 'baseline'
        VIZ_STATE['model_ref'] = baseline_model

    baseline_results = {}
    for name, text in benchmark_texts.items():
        baseline_results[name] = evaluate_benchmark(baseline_model, text, name, num_batches=num_batches)

    # Evaluate fine-tuned
    print("\n" + "=" * 70)
    print("EVALUATING FINE-TUNED MODEL")
    print("=" * 70)
    with VIZ_STATE['lock']:
        VIZ_STATE['current_model'] = 'finetuned'
        VIZ_STATE['model_ref'] = finetuned_model

    finetuned_results = {}
    for name, text in benchmark_texts.items():
        finetuned_results[name] = evaluate_benchmark(finetuned_model, text, name, num_batches=num_batches)

    # Print summary
    print("\n" + "=" * 70)
    print("VALIDATION RESULTS SUMMARY")
    print("=" * 70)
    print(f"\n{'Benchmark':<15} {'Baseline':<12} {'Fine-Tuned':<12} {'Δ Accuracy':<12} {'Layer (B→F)'}")
    print("-" * 70)

    for name in VALIDATION_BENCHMARKS.keys():
        baseline_acc = baseline_results[name]['accuracy']
        finetuned_acc = finetuned_results[name]['accuracy']
        delta = finetuned_acc - baseline_acc
        baseline_layer = baseline_results[name]['dominant_layer']
        finetuned_layer = finetuned_results[name]['dominant_layer']

        delta_str = f"{delta:+.4f}"
        print(f"{name:<15} {baseline_acc:.4f}       {finetuned_acc:.4f}       {delta_str}       L{baseline_layer} → L{finetuned_layer}")

    # Save results
    results = {
        'baseline': baseline_results,
        'finetuned': finetuned_results,
        'metadata': {
            'baseline_checkpoint': baseline_checkpoint,
            'finetuned_checkpoint': finetuned_checkpoint,
            'num_batches_per_benchmark': num_batches,
        }
    }

    if output_dir:
        output_path = Path(output_dir) / "validation_results.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"\n✓ Results saved to {output_path}")

    return results


# ========== LIVE VISUALIZATION SERVER ==========

def create_viz_dash_app():
    """Create Dash app for live visualization during validation"""
    if not DASH_AVAILABLE:
        return None

    app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])

    app.layout = dbc.Container([
        dbc.Row([
            dbc.Col([
                html.H1("🐉 BDH Validation Live Monitor", className="text-center mb-2"),
                html.Div(id="status-display", className="text-center text-muted mb-4")
            ])
        ]),

        dbc.Row([
            dbc.Col([
                dcc.Graph(id="activation-graph", style={"height": "600px"})
            ], width=12)
        ]),

        dcc.Interval(id='interval-component', interval=2000, n_intervals=0)  # Update every 2s
    ], fluid=True)

    @app.callback(
        Output("status-display", "children"),
        Output("activation-graph", "figure"),
        Input("interval-component", "n_intervals")
    )
    def update_visualization(n):
        with VIZ_STATE['lock']:
            model_name = VIZ_STATE.get('current_model', 'N/A')
            benchmark = VIZ_STATE.get('current_benchmark', 'N/A')
            activations = VIZ_STATE.get('activations', {})
            text_sample = VIZ_STATE.get('current_text', 'Waiting for data...')[:50]

        status = f"Model: {model_name.upper()} | Benchmark: {benchmark} | Text: \"{text_sample}...\""

        # Create activation visualization
        fig = go.Figure()

        if activations and 'layer_outputs' in activations:
            z_offset = 0
            layer_spacing = 2.0

            for layer_idx, layer_output in enumerate(activations['layer_outputs']):
                act = layer_output.squeeze().cpu().numpy()

                if act.ndim == 1:
                    act = act.reshape(-1, 1)
                elif act.ndim > 2:
                    act = act.reshape(-1, act.shape[-1])

                # Sample neurons
                max_neurons = 500
                n_neurons = min(act.shape[0], max_neurons)

                import numpy as np
                theta = np.linspace(0, 2*np.pi, n_neurons, endpoint=False)
                radius = 2.0

                x = radius * np.cos(theta)
                y = radius * np.sin(theta)
                z = np.full_like(x, z_offset)

                # Color by activation
                colors = np.mean(np.abs(act[:n_neurons]), axis=1) if act.shape[1] > 1 else np.abs(act[:n_neurons].squeeze())
                colors = (colors - colors.min()) / (colors.max() - colors.min() + 1e-8)

                fig.add_trace(go.Scatter3d(
                    x=x, y=y, z=z,
                    mode='markers',
                    name=f'Layer {layer_idx}',
                    marker=dict(size=4, color=colors, colorscale='Plasma', opacity=0.8, cmin=0, cmax=1),
                    hovertemplate=f"<b>Layer {layer_idx}</b><br>Act: %{{marker.color:.3f}}<extra></extra>"
                ))

                z_offset += layer_spacing

        fig.update_layout(
            scene=dict(
                xaxis_title="X",
                yaxis_title="Y",
                zaxis_title="Layer",
                camera=dict(eye=dict(x=1.5, y=1.5, z=1.2)),
                bgcolor='rgba(240, 240, 240, 1)'
            ),
            title=f"Live Activations: {model_name.upper()} on {benchmark}",
            showlegend=True,
            height=600,
            margin=dict(l=0, r=0, t=40, b=0)
        )

        return status, fig

    return app


def run_viz_server(viz_checkpoint: str, viz_gpu: int, port: int = 8050):
    """Run visualization server on separate GPU"""
    print(f"\n{'='*70}")
    print(f"STARTING VISUALIZATION SERVER")
    print(f"{'='*70}")
    print(f"Visualization GPU: cuda:{viz_gpu}")
    print(f"Port: {port}")
    print(f"URL: http://localhost:{port}")
    print(f"{'='*70}\n")

    if not DASH_AVAILABLE:
        print("⚠️  Visualization disabled (dash/plotly not installed)")
        return

    # Load model for visualization on separate GPU
    viz_device = torch.device(f'cuda:{viz_gpu}' if torch.cuda.is_available() else 'cpu')
    viz_model, _ = load_model_for_device(viz_checkpoint, viz_device)

    with VIZ_STATE['lock']:
        VIZ_STATE['viz_model'] = viz_model

    # Create and run app
    app = create_viz_dash_app()
    if app:
        app.run(host='0.0.0.0', port=port, debug=False)


def main():
    parser = argparse.ArgumentParser(description="Validation with Live Visualization")
    parser.add_argument('--baseline', type=str, required=True, help='Baseline checkpoint path')
    parser.add_argument('--finetuned', type=str, required=True, help='Fine-tuned checkpoint path')
    parser.add_argument('--eval-gpu', type=str, default='cuda:0', help='GPU for validation (default: cuda:0)')
    parser.add_argument('--viz-gpu', type=int, default=2, help='GPU for visualization (default: 2, can use 1)')
    parser.add_argument('--viz-port', type=int, default=8050, help='Visualization server port (default: 8050)')
    parser.add_argument('--num-batches', type=int, default=100, help='Batches per benchmark (default: 100)')
    parser.add_argument('--output-dir', type=str, default=None, help='Output directory for results')
    parser.add_argument('--no-viz', action='store_true', help='Disable visualization server')

    args = parser.parse_args()

    # Start visualization server in background thread
    if not args.no_viz and DASH_AVAILABLE:
        viz_thread = threading.Thread(
            target=run_viz_server,
            args=(args.finetuned, args.viz_gpu, args.viz_port),
            daemon=True
        )
        viz_thread.start()
        time.sleep(3)  # Give server time to start

    # Run validation
    results = run_validation_suite(
        baseline_checkpoint=args.baseline,
        finetuned_checkpoint=args.finetuned,
        eval_device=args.eval_gpu,
        num_batches=args.num_batches,
        output_dir=args.output_dir
    )

    print("\n✅ Validation complete!")
    if not args.no_viz and DASH_AVAILABLE:
        print(f"\n🌐 Visualization still running at http://localhost:{args.viz_port}")
        print("   Press Ctrl+C to exit\n")
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            print("\nShutting down...")


if __name__ == "__main__":
    main()
