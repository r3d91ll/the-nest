#!/usr/bin/env python3
"""
Progressive Layer-by-Layer Training Script

Implements 10-cycle training protocol with layer freezing:
- Cycles 1-10: Each cycle trains Phase 1→2→3→4 (10K iterations/cycle)
- Phase 1 (3K): Layer 0 only (all others frozen)
- Phase 2 (3K): Layer 1 only (all others frozen)
- Phase 3 (2K): Layer 2 only (all others frozen)
- Phase 4 (2K): All layers together (Layers 0+1+2)

Total: 100,000 iterations = 10 cycles × (3K + 3K + 2K + 2K)

Saves checkpoints every 10K iterations for foundation quality testing.
"""

import os
import sys
import json
import time
import argparse
from pathlib import Path
from datetime import datetime

# Add BDH root to path
BDH_ROOT = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(BDH_ROOT))

import torch
import torch.nn as nn
from torch.nn import functional as F

from bdh import BDH, BDHConfig

# Add src to path for utilities
sys.path.insert(0, str(BDH_ROOT / 'src'))
from utils import add_clean_start_argument, handle_clean_start, generate_experiment_readme


# Configuration
CONFIG = {
    "experiment": "BDH_Progressive_85-L0",
    "version": "1.0",
    "hypothesis": "Progressive layer-by-layer training with L0 constrained to 85 primitives builds superior compositional foundations compared to standard end-to-end training",

    # Training parameters
    "batch_size": 1,
    "block_size": 256,
    "learning_rate": 3e-4,
    "max_cycles": 10,
    "iterations_per_cycle": 10000,  # 3K + 3K + 2K + 2K
    "total_iterations": 100000,

    # Model architecture
    "model": {
        "n_embd": 1200,
        "n_layer": 12,
        "n_head": 8,
        "vocab_size": 256,
        "layer0_topk": 85,  # CONSTRAINED to 85 primitives
        "dropout": 0.0
    },

    # Phase structure (per cycle)
    "phases": {
        "phase1": {
            "name": "Phase 1: Layer 0 Character Recognition",
            "iterations": 3000,
            "dataset": "phase1_characters/curriculum.jsonl",
            "frozen_layers": list(range(1, 12)),  # Freeze layers 1-11
            "active_layers": [0],
            "description": "Train Layer 0 only for character primitive recognition"
        },
        "phase2": {
            "name": "Phase 2: Layer 1 Syllable Composition",
            "iterations": 3000,
            "dataset": "phase2_syllables/curriculum.jsonl",
            "frozen_layers": [0] + list(range(2, 12)),  # Freeze L0 and L2-L11
            "active_layers": [1],
            "description": "Train Layer 1 only for syllable pattern composition"
        },
        "phase3": {
            "name": "Phase 3: Layer 2 Word Formation",
            "iterations": 2000,
            "dataset": "phase3_words/curriculum.jsonl",
            "frozen_layers": [0, 1] + list(range(3, 12)),  # Freeze L0-L1 and L3-L11
            "active_layers": [2],
            "description": "Train Layer 2 only for word formation from syllables"
        },
        "phase4": {
            "name": "Phase 4: Compositional Integration",
            "iterations": 2000,
            "dataset": "phase4_integration/curriculum.jsonl",
            "frozen_layers": list(range(3, 12)),  # Freeze L3-L11, train L0+L1+L2
            "active_layers": [0, 1, 2],
            "description": "Train Layers 0+1+2 together for compositional integration"
        }
    }
}

# Paths
EXPERIMENT_DIR = Path(__file__).parent.parent
DATASET_BASE = BDH_ROOT / "training-datasets" / "pedagogies" / "progressive_foundation"
OUTPUT_DIR = EXPERIMENT_DIR / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S")
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
METRICS_FILE = OUTPUT_DIR / "metrics.jsonl"


def load_dataset(dataset_path: Path):
    """Load JSONL dataset into memory."""
    print(f"Loading dataset: {dataset_path}")
    examples = []
    with open(dataset_path, 'r', encoding='utf-8') as f:
        for line in f:
            data = json.loads(line)
            examples.append(data['text'])
    print(f"  Loaded {len(examples):,} examples")
    return examples


def encode_text(text: str) -> list:
    """Encode text to byte-level tokens (0-255)."""
    return list(text.encode('utf-8', errors='ignore'))


def get_batch(dataset: list, block_size: int, batch_size: int, device: str):
    """Sample a batch from dataset."""
    # Pick random examples
    examples = [dataset[i] for i in torch.randint(len(dataset), (batch_size,))]

    # Encode and truncate/pad
    encoded = []
    for text in examples:
        tokens = encode_text(text)
        if len(tokens) > block_size + 1:
            tokens = tokens[:block_size + 1]
        encoded.append(tokens)

    # Create batch tensors
    x_batch = []
    y_batch = []

    for tokens in encoded:
        if len(tokens) < block_size + 1:
            # Pad with zeros
            tokens = tokens + [0] * (block_size + 1 - len(tokens))

        x_batch.append(tokens[:-1])
        y_batch.append(tokens[1:])

    x = torch.tensor(x_batch, dtype=torch.long, device=device)
    y = torch.tensor(y_batch, dtype=torch.long, device=device)

    return x, y


def freeze_layers(model: BDH, frozen_layer_indices: list):
    """Freeze specified layers by setting requires_grad=False."""
    for layer_idx in frozen_layer_indices:
        # Freeze attention
        if layer_idx < len(model.transformer.h):
            block = model.transformer.h[layer_idx]
            for param in block.parameters():
                param.requires_grad = False


def unfreeze_all_layers(model: BDH):
    """Unfreeze all layers."""
    for param in model.parameters():
        param.requires_grad = True


def train_phase(
    model: BDH,
    optimizer: torch.optim.Optimizer,
    dataset: list,
    phase_name: str,
    phase_iterations: int,
    frozen_layers: list,
    active_layers: list,
    global_iteration: int,
    config: dict,
    device: str
):
    """
    Train a single phase with layer freezing.

    Args:
        model: BDH model
        optimizer: Optimizer
        dataset: List of training examples
        phase_name: Name of phase (for logging)
        phase_iterations: Number of iterations in this phase
        frozen_layers: Indices of layers to freeze
        active_layers: Indices of layers to train
        global_iteration: Starting global iteration count
        config: Training config
        device: Device (cuda/cpu)

    Returns:
        int: New global iteration count
    """
    print(f"\n{'='*80}")
    print(f"{phase_name}")
    print(f"  Active layers: {active_layers}")
    print(f"  Frozen layers: {frozen_layers if frozen_layers else 'None'}")
    print(f"  Iterations: {phase_iterations:,}")
    print(f"{'='*80}\n")

    # Freeze/unfreeze layers
    unfreeze_all_layers(model)
    if frozen_layers:
        freeze_layers(model, frozen_layers)

    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100 * trainable_params / total_params:.1f}%)\n")

    # Training loop
    model.train()
    phase_start_time = time.time()

    for iteration in range(phase_iterations):
        # Get batch
        x, y = get_batch(
            dataset,
            config['block_size'],
            config['batch_size'],
            device
        )

        # Forward pass
        logits, loss = model(x, y)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Logging
        global_iteration += 1

        if (iteration + 1) % 100 == 0 or iteration == 0:
            elapsed = time.time() - phase_start_time
            tokens_per_sec = ((iteration + 1) * config['batch_size'] * config['block_size']) / elapsed if elapsed > 0 else 0

            print(f"[Global {global_iteration:6d}] Phase iter {iteration + 1:4d}/{phase_iterations:,} | "
                  f"Loss: {loss.item():.4f} | {tokens_per_sec:.0f} tok/s")

            # Log metrics
            with open(METRICS_FILE, 'a') as f:
                json.dump({
                    'global_iteration': global_iteration,
                    'phase_iteration': iteration + 1,
                    'phase': phase_name,
                    'active_layers': active_layers,
                    'loss': loss.item(),
                    'tokens_per_sec': tokens_per_sec,
                    'timestamp': time.time()
                }, f)
                f.write('\n')

    return global_iteration


def save_checkpoint(model: BDH, optimizer: torch.optim.Optimizer, cycle: int, global_iteration: int):
    """Save checkpoint at cycle boundary."""
    checkpoint_path = CHECKPOINT_DIR / f"checkpoint_cycle{cycle:02d}_iter{global_iteration:06d}.pt"

    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'cycle': cycle,
        'global_iteration': global_iteration,
        'config': CONFIG
    }, checkpoint_path)

    print(f"\n✓ Checkpoint saved: {checkpoint_path.name}")


def main():
    # Parse arguments
    parser = add_clean_start_argument(argparse.ArgumentParser(
        description="Progressive Layer-by-Layer Training"
    ))
    parser.add_argument('--cycles', type=int, default=10,
                       help='Number of training cycles (default: 10 for 100K iterations, use 2 for 20K comparison)')
    args = parser.parse_args()

    # Override cycle count if specified
    if args.cycles != 10:
        CONFIG['max_cycles'] = args.cycles
        CONFIG['total_iterations'] = args.cycles * CONFIG['iterations_per_cycle']
        print(f"\n⚠️  Running {args.cycles} cycles = {CONFIG['total_iterations']:,} iterations (modified from default 100K)")

    # Setup output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    handle_clean_start(OUTPUT_DIR, args.clean_start)

    # Save config
    config_path = OUTPUT_DIR / "config.json"
    with open(config_path, 'w') as f:
        json.dump(CONFIG, f, indent=2)
    print(f"✓ Config saved: {config_path}")

    # Generate README
    generate_experiment_readme(
        output_dir=OUTPUT_DIR,
        config=CONFIG,
        experiment_name="BDH Progressive 85-L0",
        hypothesis=CONFIG['hypothesis'],
        architecture_notes="12 layers × 1200D × 8 heads, Layer 0 constrained to top-85 activations"
    )

    # Device
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"\n✓ Using device: {device}")
    if device == 'cuda':
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

    # Load datasets
    print("\n" + "="*80)
    print("Loading Training Datasets")
    print("="*80)

    datasets = {}
    for phase_key, phase_config in CONFIG['phases'].items():
        dataset_path = DATASET_BASE / phase_config['dataset']
        datasets[phase_key] = load_dataset(dataset_path)

    # Initialize model
    print("\n" + "="*80)
    print("Initializing Model")
    print("="*80)

    # Create BDHConfig from dict (filter out layer0_topk, it's used in training loop)
    config_params = {k: v for k, v in CONFIG['model'].items() if k != 'layer0_topk'}
    model_config = BDHConfig(**config_params)
    model = BDH(model_config).to(device)

    total_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel: {CONFIG['model']['n_layer']} layers × {CONFIG['model']['n_embd']}D × {CONFIG['model']['n_head']} heads")
    print(f"Parameters: {total_params:,}")
    print(f"Layer 0 constraint: top-{CONFIG['model']['layer0_topk']} activations")

    # Optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=CONFIG['learning_rate'])

    # Training
    print("\n" + "="*80)
    print("Progressive Layer-by-Layer Training")
    print("="*80)
    print(f"Total cycles: {CONFIG['max_cycles']}")
    print(f"Iterations per cycle: {CONFIG['iterations_per_cycle']:,}")
    print(f"Total iterations: {CONFIG['total_iterations']:,}")

    global_iteration = 0

    for cycle in range(1, CONFIG['max_cycles'] + 1):
        print(f"\n{'#'*80}")
        print(f"# CYCLE {cycle}/{CONFIG['max_cycles']}")
        print(f"{'#'*80}")

        # Phase 1: Layer 0 only
        global_iteration = train_phase(
            model=model,
            optimizer=optimizer,
            dataset=datasets['phase1'],
            phase_name=CONFIG['phases']['phase1']['name'],
            phase_iterations=CONFIG['phases']['phase1']['iterations'],
            frozen_layers=CONFIG['phases']['phase1']['frozen_layers'],
            active_layers=CONFIG['phases']['phase1']['active_layers'],
            global_iteration=global_iteration,
            config=CONFIG,
            device=device
        )

        # Phase 2: Layer 1 only
        global_iteration = train_phase(
            model=model,
            optimizer=optimizer,
            dataset=datasets['phase2'],
            phase_name=CONFIG['phases']['phase2']['name'],
            phase_iterations=CONFIG['phases']['phase2']['iterations'],
            frozen_layers=CONFIG['phases']['phase2']['frozen_layers'],
            active_layers=CONFIG['phases']['phase2']['active_layers'],
            global_iteration=global_iteration,
            config=CONFIG,
            device=device
        )

        # Phase 3: Layer 2 only
        global_iteration = train_phase(
            model=model,
            optimizer=optimizer,
            dataset=datasets['phase3'],
            phase_name=CONFIG['phases']['phase3']['name'],
            phase_iterations=CONFIG['phases']['phase3']['iterations'],
            frozen_layers=CONFIG['phases']['phase3']['frozen_layers'],
            active_layers=CONFIG['phases']['phase3']['active_layers'],
            global_iteration=global_iteration,
            config=CONFIG,
            device=device
        )

        # Phase 4: Layers 0+1+2 together
        global_iteration = train_phase(
            model=model,
            optimizer=optimizer,
            dataset=datasets['phase4'],
            phase_name=CONFIG['phases']['phase4']['name'],
            phase_iterations=CONFIG['phases']['phase4']['iterations'],
            frozen_layers=CONFIG['phases']['phase4']['frozen_layers'],
            active_layers=CONFIG['phases']['phase4']['active_layers'],
            global_iteration=global_iteration,
            config=CONFIG,
            device=device
        )

        # Save checkpoint at cycle boundary
        save_checkpoint(model, optimizer, cycle, global_iteration)

    # Final save
    final_model_path = OUTPUT_DIR / "final_model.pt"
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'config': CONFIG,
        'global_iteration': global_iteration
    }, final_model_path)

    print(f"\n{'='*80}")
    print("✓ Progressive Training Complete!")
    print(f"  Total iterations: {global_iteration:,}")
    print(f"  Final model: {final_model_path}")
    print(f"  Checkpoints: {CHECKPOINT_DIR}")
    print(f"  Metrics: {METRICS_FILE}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
