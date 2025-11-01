"""
Reward-Modulated Fine-Tuning on Multi-Domain Test Set

Phase 2: Baseline (35% test, no learning) - proves no inference learning
Phase 3: Fine-tune (100% test, reward modulation) - sequential by domain

Hypothesis: Backprop builds network structure, reward modulation strengthens
successful activation patterns ("muscle memory") in geometric semantic space.
"""

import sys
import os
sys.path.insert(0, os.path.abspath('../../..'))
sys.path.insert(0, os.path.abspath('.'))

import torch
import torch.nn as nn
from pathlib import Path
import json
from datetime import datetime
import random

from bdh import BDHConfig
from src.models.bdh_instrumented import InstrumentedBDH

# Configuration
BATCH_SIZE = 16
BLOCK_SIZE = 256
LEARNING_RATE = 1e-4  # Lower for fine-tuning
BASELINE_FRACTION = 0.35  # 35% for baseline
CHECKPOINT_PATH = "../runs/balanced_20251101_084732/checkpoint_iter_4999.pt"

# Device
if torch.cuda.is_available():
    device = 'cuda:0'
    torch.cuda.set_device(0)
else:
    device = 'cpu'

print(f"Using device: {device}")
if device.startswith('cuda'):
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# Output directory
OUTPUT_DIR = Path("../runs") / f"finetune_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Domains in order
DOMAINS = [
    ('MATH', '../data/processed/MATH/test.txt'),
    ('gsm8k_balanced', '../data/processed/gsm8k_balanced/test.txt'),
    ('arc', '../data/processed/arc/test.txt'),
    ('logic_reasoning', '../data/processed/logic_reasoning/test.txt'),
    ('lsat', '../data/processed/lsat/test.txt'),
    ('folio', '../data/processed/folio/test.txt'),
    ('mbpp', '../data/processed/mbpp/test.txt'),
    ('gutenberg', '../data/processed/gutenberg/test.txt'),
]


def load_trained_model(checkpoint_path):
    """Load the trained model from checkpoint"""
    print(f"\nLoading checkpoint: {checkpoint_path}")

    # Initialize model with same config
    config = BDHConfig(
        vocab_size=256,
        n_embd=256,
        n_layer=6,
        n_head=4,
    )

    model = InstrumentedBDH(config)

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)

    print(f"Loaded model from iteration {checkpoint['iteration']}")
    print(f"Train loss at checkpoint: {checkpoint['train_loss']:.4f}")

    return model, config


def load_domain_data(filepath):
    """Load all text from a domain file"""
    with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
        text = f.read()
    return text


def get_batch_from_text(text, batch_size, block_size):
    """Create a batch from text data"""
    x_list, y_list = [], []

    # Encode entire text
    tokens = list(text.encode('utf-8', errors='ignore'))

    if len(tokens) < block_size + 1:
        # Text too short, pad it
        tokens.extend([0] * (block_size + 1 - len(tokens)))

    for _ in range(batch_size):
        # Random starting position
        max_start = len(tokens) - block_size - 1
        if max_start <= 0:
            start = 0
        else:
            start = random.randint(0, max_start)

        # Extract sequence
        seq = tokens[start:start + block_size + 1]

        # Create x, y
        x = torch.tensor(seq[:block_size], dtype=torch.long)
        y = torch.tensor(seq[1:block_size + 1], dtype=torch.long)

        x_list.append(x)
        y_list.append(y)

    return torch.stack(x_list), torch.stack(y_list)


def calculate_accuracy(logits, targets):
    """Calculate per-token accuracy"""
    predictions = logits.argmax(dim=-1)
    correct = (predictions == targets).float()
    return correct.mean()


def analyze_layer_activations(model, x, y):
    """Analyze layer activation patterns during forward pass"""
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

    model.disable_capture()
    return layer_stats, logits, loss


def baseline_evaluation(model, domain_text, num_batches, domain_name):
    """Phase 2: Baseline evaluation WITHOUT learning"""
    print(f"\n{'='*80}")
    print(f"BASELINE EVALUATION: {domain_name} (no learning)")
    print(f"Batches: {num_batches}")
    print(f"{'='*80}")

    model.eval()

    total_loss = 0.0
    total_accuracy = 0.0
    layer_activations = []

    with torch.no_grad():
        for i in range(num_batches):
            x, y = get_batch_from_text(domain_text, BATCH_SIZE, BLOCK_SIZE)
            x, y = x.to(device), y.to(device)

            # Get activations and predictions
            layer_stats, logits, loss = analyze_layer_activations(model, x, y)

            # Calculate accuracy
            accuracy = calculate_accuracy(logits, y)

            total_loss += loss.item()
            total_accuracy += accuracy.item()
            layer_activations.append(layer_stats)

            if (i + 1) % 10 == 0:
                print(f"  Batch {i+1}/{num_batches} | Loss: {loss.item():.4f} | Acc: {accuracy.item():.4f}", end='\r')

    avg_loss = total_loss / num_batches
    avg_accuracy = total_accuracy / num_batches

    # Average layer activations
    avg_layer_stats = {}
    for layer_idx in range(6):
        layer_key = f'layer_{layer_idx}'
        avg_layer_stats[layer_key] = {
            'mean': sum(s[layer_key]['mean'] for s in layer_activations) / len(layer_activations),
            'max': max(s[layer_key]['max'] for s in layer_activations),
            'sparsity': sum(s[layer_key]['sparsity'] for s in layer_activations) / len(layer_activations),
        }

    print(f"\n  Baseline Loss: {avg_loss:.4f}")
    print(f"  Baseline Accuracy: {avg_accuracy:.4f}")

    # Find dominant layer
    max_layer = max(range(6), key=lambda i: avg_layer_stats[f'layer_{i}']['max'])
    print(f"  Dominant Layer: L{max_layer} (max={avg_layer_stats[f'layer_{max_layer}']['max']:.2f})")

    return {
        'loss': avg_loss,
        'accuracy': avg_accuracy,
        'layer_activations': avg_layer_stats,
        'dominant_layer': max_layer,
    }


def reward_modulated_finetune(model, optimizer, domain_text, num_batches, domain_name):
    """Phase 3: Fine-tune WITH reward-modulated gradient scaling"""
    print(f"\n{'='*80}")
    print(f"REWARD-MODULATED FINE-TUNING: {domain_name}")
    print(f"Batches: {num_batches}")
    print(f"{'='*80}")

    model.train()

    history = {
        'loss': [],
        'accuracy': [],
        'reward_scale': [],
    }

    # Track layer activations every 100 batches
    layer_activation_snapshots = []

    for i in range(num_batches):
        x, y = get_batch_from_text(domain_text, BATCH_SIZE, BLOCK_SIZE)
        x, y = x.to(device), y.to(device)

        # Forward pass with activation capture (only every 100 batches to save memory)
        if i % 100 == 0 or i == num_batches - 1:
            layer_stats, logits, loss = analyze_layer_activations(model, x, y)
            layer_activation_snapshots.append((i, layer_stats))
        else:
            logits, loss = model(x, y)

        # Calculate accuracy
        accuracy = calculate_accuracy(logits, y)

        # Calculate reward-based gradient scale
        reward = accuracy.item()
        scale = 0.1 + 0.9 * reward  # Map [0, 1] → [0.1, 1.0]

        # Backward pass
        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        # Scale gradients by reward
        for param in model.parameters():
            if param.grad is not None:
                param.grad *= scale

        # Optimizer step
        optimizer.step()

        # Record metrics
        history['loss'].append(loss.item())
        history['accuracy'].append(accuracy.item())
        history['reward_scale'].append(scale)

        if (i + 1) % 10 == 0:
            recent_loss = sum(history['loss'][-10:]) / 10
            recent_acc = sum(history['accuracy'][-10:]) / 10
            recent_scale = sum(history['reward_scale'][-10:]) / 10
            print(f"  Batch {i+1}/{num_batches} | Loss: {recent_loss:.4f} | Acc: {recent_acc:.4f} | Scale: {recent_scale:.3f}", end='\r')

    print()

    # Calculate final metrics (last 100 batches)
    final_loss = sum(history['loss'][-100:]) / min(100, len(history['loss']))
    final_acc = sum(history['accuracy'][-100:]) / min(100, len(history['accuracy']))

    # Get final layer activations
    _, final_layer_stats = layer_activation_snapshots[-1]
    max_layer = max(range(6), key=lambda i: final_layer_stats[f'layer_{i}']['max'])

    print(f"  Final Loss: {final_loss:.4f}")
    print(f"  Final Accuracy: {final_acc:.4f}")
    print(f"  Dominant Layer: L{max_layer} (max={final_layer_stats[f'layer_{max_layer}']['max']:.2f})")

    return {
        'final_loss': final_loss,
        'final_accuracy': final_acc,
        'layer_activations': final_layer_stats,
        'dominant_layer': max_layer,
        'layer_snapshots': layer_activation_snapshots,
        'history': {
            'loss': history['loss'][::10],  # Subsample to save space
            'accuracy': history['accuracy'][::10],
            'reward_scale': history['reward_scale'][::10],
        }
    }


def main():
    print(f"\n{'='*80}")
    print("REWARD-MODULATED FINE-TUNING EXPERIMENT")
    print(f"{'='*80}")
    print(f"Output: {OUTPUT_DIR}")
    print(f"Device: {device}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")
    print(f"Baseline fraction: {BASELINE_FRACTION}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"{'='*80}\n")

    # Load trained model
    model, config = load_trained_model(CHECKPOINT_PATH)

    # Initialize optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    # Save config
    config_dict = {
        'checkpoint': str(CHECKPOINT_PATH),
        'learning_rate': LEARNING_RATE,
        'baseline_fraction': BASELINE_FRACTION,
        'batch_size': BATCH_SIZE,
        'block_size': BLOCK_SIZE,
        'domains': [name for name, _ in DOMAINS],
    }
    with open(OUTPUT_DIR / "config.json", 'w') as f:
        json.dump(config_dict, f, indent=2)

    results = {
        'baseline': {},
        'finetuned': {},
        'improvement': {},
    }

    # PHASE 2: Baseline evaluation (35% of each domain)
    print(f"\n{'='*80}")
    print("PHASE 2: BASELINE EVALUATION (35%, no learning)")
    print(f"{'='*80}")

    for domain_name, domain_path in DOMAINS:
        print(f"\nLoading domain: {domain_name}")
        domain_text = load_domain_data(domain_path)

        # Calculate number of batches (35% of reasonable sample)
        # Estimate ~100 batches per domain for baseline
        baseline_batches = int(100 * BASELINE_FRACTION)

        baseline_results = baseline_evaluation(model, domain_text, baseline_batches, domain_name)
        results['baseline'][domain_name] = baseline_results

        # Clear memory
        del domain_text
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    # Save baseline results
    with open(OUTPUT_DIR / "baseline_results.json", 'w') as f:
        json.dump(results['baseline'], f, indent=2)

    # PHASE 3: Sequential fine-tuning (100% of each domain)
    print(f"\n{'='*80}")
    print("PHASE 3: REWARD-MODULATED FINE-TUNING (100%, sequential)")
    print(f"{'='*80}")

    for domain_name, domain_path in DOMAINS:
        print(f"\nLoading domain: {domain_name}")
        domain_text = load_domain_data(domain_path)

        # Full fine-tuning: ~300 batches per domain
        finetune_batches = 300

        finetune_results = reward_modulated_finetune(
            model, optimizer, domain_text, finetune_batches, domain_name
        )
        results['finetuned'][domain_name] = finetune_results

        # Calculate improvement
        baseline_acc = results['baseline'][domain_name]['accuracy']
        final_acc = finetune_results['final_accuracy']
        improvement = ((final_acc - baseline_acc) / baseline_acc) * 100

        results['improvement'][domain_name] = {
            'baseline_accuracy': baseline_acc,
            'final_accuracy': final_acc,
            'improvement_percent': improvement,
            'baseline_loss': results['baseline'][domain_name]['loss'],
            'final_loss': finetune_results['final_loss'],
        }

        print(f"  Improvement: {improvement:+.2f}%")

        # Save checkpoint after each domain
        checkpoint_path = OUTPUT_DIR / f"checkpoint_after_{domain_name}.pt"
        torch.save({
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'domain': domain_name,
        }, checkpoint_path)
        print(f"  💾 Saved: {checkpoint_path.name}")

        # Clear memory
        del domain_text
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    # Save final results
    with open(OUTPUT_DIR / "results.json", 'w') as f:
        # Remove layer snapshots to reduce file size
        results_to_save = results.copy()
        for domain in results_to_save['finetuned']:
            if 'layer_snapshots' in results_to_save['finetuned'][domain]:
                del results_to_save['finetuned'][domain]['layer_snapshots']
        json.dump(results_to_save, f, indent=2)

    # Print summary
    print(f"\n{'='*80}")
    print("EXPERIMENT COMPLETE")
    print(f"{'='*80}")
    print("\nImprovement Summary:")
    for domain_name, _ in DOMAINS:
        imp = results['improvement'][domain_name]
        print(f"  {domain_name:20s}: {imp['baseline_accuracy']:.4f} → {imp['final_accuracy']:.4f} ({imp['improvement_percent']:+.2f}%)")

    avg_improvement = sum(r['improvement_percent'] for r in results['improvement'].values()) / len(DOMAINS)
    print(f"\n  Average Improvement: {avg_improvement:+.2f}%")

    # Show layer dominance changes
    print(f"\nLayer Dominance Evolution:")
    for domain_name, _ in DOMAINS:
        baseline_layer = results['baseline'][domain_name]['dominant_layer']
        final_layer = results['finetuned'][domain_name]['dominant_layer']
        if baseline_layer != final_layer:
            print(f"  {domain_name:20s}: L{baseline_layer} → L{final_layer}")
        else:
            print(f"  {domain_name:20s}: L{baseline_layer} (unchanged)")

    print(f"\nOutput: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
