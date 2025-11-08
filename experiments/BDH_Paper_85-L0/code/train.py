#!/usr/bin/env python3
"""
BDH Pre-training Script

Train 500M parameter BDH model with 3-phase elementary curriculum.
Tracks comprehensive metrics (traditional + BDH-specific + system).

Pre-training strategy: Use 100% of curriculum data (no train/val split).
Validation will come from external held-out benchmarks (MATH, ARC, etc.).
"""

import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn

# Add BDH root to path
BDH_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(BDH_ROOT))

# Import top-k BDH model (modified for Layer 0 constraint)
from bdh_topk import BDH, BDHConfig
from topk_constraint import apply_topk_constraint, compute_topk_stats, compute_unconstrained_stats
from dataset import MultiPhaseDataset
from src.models.bdh_metrics import BDHMetricsLogger, compute_hebbian_sparsity, compute_deff_and_beta
from src.utils import add_clean_start_argument, handle_clean_start, generate_experiment_readme

# Try to import psutil for system metrics
try:
    import psutil
    HAS_PSUTIL = True
except ImportError:
    HAS_PSUTIL = False
    print("Warning: psutil not installed, system metrics will be limited")


def compute_layer0_stats_manual(model, input_ids, config):
    """
    Manually compute Layer 0 statistics (works with torch.compile).

    torch.compile excludes side-effect code (self.layer0_stats =), so we
    compute stats explicitly here.
    """
    import torch.nn.functional as F

    # Get original model if compiled
    orig_model = model._orig_mod if hasattr(model, '_orig_mod') else model

    with torch.no_grad():
        # Replicate Layer 0 forward pass
        x = orig_model.embed(input_ids).unsqueeze(1)  # B, 1, T, D
        x = orig_model.ln(x)

        # Layer 0 encoder
        x_latent = x @ orig_model.encoder  # B, nh, T, N
        x_sparse = F.relu(x_latent)

        # Compute stats based on whether constraint is active
        if hasattr(config, 'layer0_topk') and config.layer0_topk is not None:
            # CONSTRAINED: Apply constraint and compute stats
            x_sparse_original = x_sparse.clone()
            x_constrained = apply_topk_constraint(x_sparse, k=config.layer0_topk)
            stats = compute_topk_stats(x_sparse_original, x_constrained, k=config.layer0_topk)
        else:
            # UNCONSTRAINED: Compute unconstrained stats
            stats = compute_unconstrained_stats(x_sparse)

    return stats


class InstrumentedBDH(BDH):
    """
    BDH model instrumented to capture internal state for metrics.

    Stores xy_sparse activations during forward pass for BDH metrics logging.
    """

    def __init__(self, config):
        super().__init__(config)
        self.collect_metrics = False
        self.hebbian_activations = []

    def forward(self, idx, targets=None):
        """Forward pass with optional metric collection."""
        C = self.config
        B, T = idx.size()
        D = C.n_embd
        nh = C.n_head
        N = D * C.mlp_internal_dim_multiplier // nh

        if self.collect_metrics:
            self.hebbian_activations.clear()

        x = self.embed(idx).unsqueeze(1)  # B, 1, T, D
        x = self.ln(x)

        for level in range(C.n_layer):
            x_latent = x @ self.encoder  # B, nh, T, N
            x_sparse = torch.nn.functional.relu(x_latent)

            # ============================================================
            # Apply top-k constraint on Layer 0 (FOR METRICS COLLECTION)
            # ============================================================
            if level == 0 and hasattr(C, 'layer0_topk'):
                x_sparse = apply_topk_constraint(x_sparse, k=C.layer0_topk)
            # ============================================================

            yKV = self.attn(Q=x_sparse, K=x_sparse, V=x)
            yKV = self.ln(yKV)

            y_latent = yKV @ self.encoder_v
            y_sparse = torch.nn.functional.relu(y_latent)

            # Hebbian co-activation (the key metric!)
            xy_sparse = x_sparse * y_sparse  # B, nh, T, N

            # Store for metrics
            if self.collect_metrics:
                self.hebbian_activations.append(xy_sparse.detach().cpu())

            xy_sparse = self.drop(xy_sparse)

            yMLP = xy_sparse.transpose(1, 2).reshape(B, 1, T, N * nh) @ self.decoder
            y = self.ln(yMLP)
            x = self.ln(x + y)

        logits = x.view(B, T, D) @ self.lm_head

        loss = None
        if targets is not None:
            loss = torch.nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
                ignore_index=-1
            )

        return logits, loss

    def get_hebbian_activations(self, idx):
        """
        Get Hebbian activations for a batch (for metrics).

        Args:
            idx: Input tensor (B, T)

        Returns:
            xy_sparse: Stacked Hebbian activations (B, n_layers, nh, T, N)
        """
        self.collect_metrics = True
        with torch.no_grad():
            self(idx)
        self.collect_metrics = False

        if len(self.hebbian_activations) > 0:
            return torch.stack(self.hebbian_activations, dim=1)
        return None


def convert_to_python_types(obj):
    """Convert numpy/torch types to Python native types for JSON serialization."""
    import numpy as np

    if isinstance(obj, dict):
        return {k: convert_to_python_types(v) for k, v in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_to_python_types(v) for v in obj]
    elif isinstance(obj, (np.integer, np.floating)):
        return float(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, torch.Tensor):
        return obj.item() if obj.numel() == 1 else obj.tolist()
    else:
        return obj


def get_gpu_stats():
    """Get GPU utilization and memory stats."""
    if not torch.cuda.is_available():
        return {'gpu_util': 0, 'gpu_mem_used': 0, 'gpu_mem_total': 0}

    # Memory
    mem_used = torch.cuda.memory_allocated() / 1024**2  # MB
    mem_total = torch.cuda.get_device_properties(0).total_memory / 1024**2  # MB

    # Utilization (requires nvidia-smi or pynvml)
    gpu_util = 0
    if HAS_PSUTIL:
        try:
            import pynvml
            pynvml.nvmlInit()
            handle = pynvml.nvmlDeviceGetHandleByIndex(0)
            util = pynvml.nvmlDeviceGetUtilizationRates(handle)
            gpu_util = util.gpu
        except:
            pass

    return {
        'gpu_util': gpu_util,
        'gpu_mem_used': mem_used,
        'gpu_mem_total': mem_total
    }


def check_convergence(loss_history: list, window: int = 500, threshold: float = 0.01) -> bool:
    """
    Check if loss has converged (plateau).

    Args:
        loss_history: List of recent losses
        window: Number of iterations to check
        threshold: Max fractional change to consider converged

    Returns:
        True if converged
    """
    if len(loss_history) < window:
        return False

    recent = loss_history[-window:]
    mean_loss = sum(recent) / len(recent)

    if mean_loss == 0:
        return False

    # Check if loss changed less than threshold %
    max_loss = max(recent)
    min_loss = min(recent)
    fractional_change = (max_loss - min_loss) / mean_loss

    return fractional_change < threshold


def compute_layer_activations(xy_sparse: torch.Tensor) -> dict:
    """
    Compute layer-wise activation statistics.

    Args:
        xy_sparse: (B, n_layers, nh, T, C)

    Returns:
        dict with layer activation stats
    """
    if xy_sparse is None or xy_sparse.numel() == 0:
        return {}

    n_layers = xy_sparse.size(1)

    # Mean activation per layer
    layer_means = []
    active_neuron_counts = []

    for layer_idx in range(n_layers):
        layer_data = xy_sparse[:, layer_idx]  # (B, nh, T, C)

        # Mean activation magnitude
        mean_act = layer_data.abs().mean().item()
        layer_means.append(mean_act)

        # Count of active neurons (non-zero after ReLU)
        # Average across batch and sequence length
        active_count = (layer_data > 0).float().mean(dim=(0, 2)).sum().item()
        active_neuron_counts.append(active_count)

    # Dominant layer (by mean activation)
    dominant_idx = layer_means.index(max(layer_means))
    dominant_value = layer_means[dominant_idx]

    # Activation spread
    activation_spread = max(layer_means) - min(layer_means) if layer_means else 0

    # Dominant layer by active neuron count
    dominant_active_idx = active_neuron_counts.index(max(active_neuron_counts))
    dominant_active_count = active_neuron_counts[dominant_active_idx]

    stats = {
        'dominant_layer': dominant_idx,
        'dominant_value': dominant_value,
        'activation_spread': activation_spread,
        'dominant_active_layer': dominant_active_idx,
        'dominant_active_count': dominant_active_count,
    }

    # Individual layer activations (magnitude)
    for i, mean_act in enumerate(layer_means):
        stats[f'layer_{i}_activation'] = mean_act

    # Individual layer active neuron counts
    for i, active_count in enumerate(active_neuron_counts):
        stats[f'layer_{i}_active_neurons'] = active_count

    return stats


def train():
    """Main training function."""
    parser = argparse.ArgumentParser(description='BDH Pre-training')
    parser = add_clean_start_argument(parser)
    parser.add_argument('--max-iters', type=int, default=100000, help='Maximum iterations')
    parser.add_argument('--lr', type=float, default=0.0001, help='Learning rate')
    parser.add_argument('--log-interval', type=int, default=10, help='Log every N iterations')
    parser.add_argument('--device', type=str, default='cuda', help='Device (cuda/cpu)')

    args = parser.parse_args()

    # Setup
    EXPERIMENT_NAME = "BDH_Paper_85-L0"
    OUTPUT_DIR = Path(__file__).parent.parent / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
    handle_clean_start(OUTPUT_DIR, args.clean_start)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")

    # Dtype selection (following Pathway BDH approach)
    dtype = (
        "bfloat16"
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported()
        else "float16"
    )
    print(f"Using dtype: {dtype}")

    # Setup autocast context and gradient scaler
    ptdtype = {'float32': torch.float32, 'bfloat16': torch.bfloat16, 'float16': torch.float16}[dtype]
    ctx = torch.amp.autocast(device_type='cuda', dtype=ptdtype) if device == 'cuda' else torch.amp.autocast(device_type='cpu', dtype=torch.float32)
    scaler = torch.amp.GradScaler(enabled=(dtype == "float16"))

    # Model configuration
    # L0 TREATMENT: Layer 0 constrained to top-85 neurons (global)
    config = BDHConfig(
        n_layer=12,
        n_embd=1140,
        n_head=10,
        dropout=0.1,
        mlp_internal_dim_multiplier=128,
        vocab_size=256,  # Byte-level
        layer0_topk=85,  # CRITICAL: Global top-85 constraint
    )

    # Save config
    config_dict = {
        'experiment': EXPERIMENT_NAME,
        'model': {
            'n_layer': config.n_layer,
            'n_embd': config.n_embd,
            'n_head': config.n_head,
            'dropout': config.dropout,
            'vocab_size': config.vocab_size,
            'layer0_topk': None  # Explicitly document: unconstrained
        },
        'training': {
            'max_iters': args.max_iters,
            'lr': args.lr,
            'block_size': 256,
            'batch_size': 1
        },
        'hypothesis': 'Baseline: Without Layer 0 constraint, primitives diffuse across thousands of neurons'
    }

    with open(OUTPUT_DIR / "config.json", 'w') as f:
        json.dump(config_dict, f, indent=2)

    # Generate README
    generate_experiment_readme(
        output_dir=OUTPUT_DIR,
        config=config_dict,
        experiment_name=EXPERIMENT_NAME,
        hypothesis="Baseline: Without Layer 0 constraint, do 85 primitives diffuse across Layer 0?",
        architecture_notes="12 layers × 1140D × 10 heads = 499.6M params (unconstrained)"
    )

    # Create model
    print("\nInitializing model...")
    model = InstrumentedBDH(config).to(device)

    # Compile model for optimization (following Pathway BDH)
    print("Compiling model...")
    model = torch.compile(model)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,} ({n_params/1e6:.1f}M)")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

    # Dataset - 85-primitive tight curriculum (8 phases)
    DATA_DIR = Path(__file__).parent.parent / "data"
    phase_files = {
        0: DATA_DIR / "phase0" / "curriculum.jsonl",
        1: DATA_DIR / "phase1" / "curriculum.jsonl",
        2: DATA_DIR / "phase2" / "curriculum.jsonl",
        3: DATA_DIR / "phase3" / "curriculum.jsonl",
        4: DATA_DIR / "phase4" / "curriculum.jsonl",
        5: DATA_DIR / "phase5" / "curriculum.jsonl",
        6: DATA_DIR / "phase6" / "curriculum.jsonl",
        7: DATA_DIR / "phase7" / "curriculum.jsonl"
    }

    # Check if curricula exist
    for phase, path in phase_files.items():
        if not path.exists():
            print(f"\nError: Phase {phase} curriculum not found: {path}")
            print("\nGenerate curricula first:")
            print("  cd /home/todd/olympus/models/BDH/training-datasets/pedagogies/experiments/three_phase_elementary")
            print(f"  python3 compose_phase{phase}.py")
            return

    # Create dataset
    dataset = MultiPhaseDataset(
        phase_files=phase_files,
        block_size=256,
        batch_size=1,
        device=device
    )

    # Metrics logger
    metrics_logger = BDHMetricsLogger(
        log_dir=OUTPUT_DIR,
        experiment_name=EXPERIMENT_NAME
    )

    # Metrics file (traditional metrics)
    metrics_file = OUTPUT_DIR / "metrics.jsonl"
    metrics_f = open(metrics_file, 'w', encoding='utf-8')

    print(f"\nStarting training...")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Metrics: {metrics_file}")
    print(f"BDH metrics: {OUTPUT_DIR / 'bdh_metrics.jsonl'}")
    print()

    # Training state
    loss_history = []
    start_time = time.time()
    last_log_time = start_time

    # Training loop
    for iteration in range(args.max_iters):
        # Get batch
        x, y, current_phase = dataset.get_batch()

        # Forward pass with mixed precision
        model.train()
        with ctx:
            logits, loss = model(x, y)

        # Backward pass with gradient scaling
        optimizer.zero_grad()
        scaler.scale(loss).backward()

        # Gradient clipping
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        # Optimizer step with scaler
        scaler.step(optimizer)
        scaler.update()

        # Track loss
        loss_val = loss.item()
        loss_history.append(loss_val)

        # Logging
        if iteration % args.log_interval == 0:
            # Compute metrics
            with torch.no_grad():
                # Accuracy
                preds = logits.argmax(dim=-1)
                acc = (preds == y).float().mean().item()

                # Perplexity
                ppl = torch.exp(loss).item()

                # BDH metrics (every 100 iterations)
                bdh_metrics = {}
                if iteration % 100 == 0:
                    try:
                        # Get original model (before compile) for metric collection
                        if hasattr(model, '_orig_mod'):
                            original_model = model._orig_mod
                        else:
                            original_model = model

                        xy_sparse = original_model.get_hebbian_activations(x)
                        if xy_sparse is not None:
                            # Hebbian sparsity
                            hebbian_sparsity = compute_hebbian_sparsity(xy_sparse)

                            # D_eff and β - use original model's embedding
                            with torch.no_grad():
                                embeddings = original_model.embed(x).view(-1, config.n_embd)
                            d_eff, d_eff_ratio, beta = compute_deff_and_beta(embeddings)

                            # Layer activations
                            layer_stats = compute_layer_activations(xy_sparse)

                            bdh_metrics = {
                                'hebbian_sparsity_pct': hebbian_sparsity,
                                'D_eff': d_eff,
                                'D_eff_ratio': d_eff_ratio,
                                'beta_collapse': beta,
                                **layer_stats
                            }
                    except Exception as e:
                        print(f"\nWarning: Could not compute BDH metrics: {e}")
                        bdh_metrics = {}

                # GPU stats
                gpu_stats = get_gpu_stats()

                # Throughput
                current_time = time.time()
                elapsed = current_time - last_log_time
                tokens_per_sec = (args.log_interval * 256 * 1) / elapsed if elapsed > 0 else 0
                last_log_time = current_time

                # Log metrics
                # Compute Layer 0 statistics manually (torch.compile excludes side effects)
                layer0_stats = compute_layer0_stats_manual(model, x, config)

                metrics = {
                    'iteration': iteration,
                    'phase': current_phase,
                    'train_loss': loss_val,
                    'train_ppl': ppl,
                    'train_acc': acc,
                    'lr': optimizer.param_groups[0]['lr'],
                    'grad_norm': grad_norm.item(),
                    'tokens_per_sec': tokens_per_sec,
                    'elapsed_time': current_time - start_time,
                    'timestamp': current_time,
                    **gpu_stats,
                    **bdh_metrics,
                    # Layer 0 top-k constraint metrics
                    'layer0_active_neurons': layer0_stats.get('active_neurons', 0),
                    'layer0_utilization': layer0_stats.get('utilization', 0.0),
                    'layer0_top_k_threshold': layer0_stats.get('top_k_threshold', 0.0),
                    'layer0_sparsity': layer0_stats.get('sparsity', 0.0),
                    'layer0_mean_activation': layer0_stats.get('mean_activation', 0.0),
                    'layer0_max_activation': layer0_stats.get('max_activation', 0.0)
                }

                # Convert to Python types for JSON serialization
                metrics_json = convert_to_python_types(metrics)
                json.dump(metrics_json, metrics_f)
                metrics_f.write('\n')
                metrics_f.flush()

                # Print
                print(f"[{iteration:6d}] Phase {current_phase} | Loss: {loss_val:.4f} | "
                      f"PPL: {ppl:6.2f} | Acc: {acc:.3f} | "
                      f"{tokens_per_sec:.0f} tok/s", end='')

                if bdh_metrics:
                    print(f" | Heb: {bdh_metrics.get('hebbian_sparsity_pct', 0):.1f}% | "
                          f"D_eff: {bdh_metrics.get('D_eff', 0)} | "
                          f"β: {bdh_metrics.get('beta_collapse', 0):.2f}", end='')

                print()

        # Check convergence for phase transition
        if iteration > 0 and iteration % 500 == 0:
            if check_convergence(loss_history):
                print(f"\n  ✓ Convergence detected at iteration {iteration}")

                # Switch to next phase if available
                if current_phase < 3:
                    next_phase = current_phase + 1
                    dataset.switch_phase(next_phase)
                    loss_history.clear()  # Reset for new phase

        # Save checkpoint
        if iteration > 0 and iteration % 5000 == 0:
            checkpoint_path = OUTPUT_DIR / "checkpoints" / f"iter_{iteration:06d}.pt"
            checkpoint_path.parent.mkdir(exist_ok=True)
            torch.save({
                'iteration': iteration,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'loss': loss_val,
                'config': config_dict
            }, checkpoint_path)
            print(f"  Saved checkpoint: {checkpoint_path.name}")

    # Cleanup
    metrics_f.close()
    metrics_logger.close()

    print(f"\n✓ Training complete!")
    print(f"  Output: {OUTPUT_DIR}")
    print(f"  Metrics: {metrics_file}")


if __name__ == "__main__":
    train()
