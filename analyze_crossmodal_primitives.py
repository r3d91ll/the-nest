#!/usr/bin/env python3
"""
Cross-Modal Primitive Analysis

Tests if BDH learns shared semantic primitives across text, image, and audio modalities.

Key Questions:
1. Do semantically related inputs (e.g., "cat" text, cat image, "meow" audio)
   activate the same neurons?
2. How many unique neurons are active across all modalities (<100 hypothesis)?
3. Does the vector space organize by meaning (good) or modality (bad)?
4. Which layer(s) show the strongest cross-modal alignment?

Usage:
    python analyze_crossmodal_primitives.py \
        --checkpoint experiments/phase1_unified_convergence/runs/RUN_NAME/checkpoints/checkpoint_final.pt \
        --output results/crossmodal_analysis/
"""

import sys
import os
import json
import argparse
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import seaborn as sns

# Add BDH root to path
BDH_ROOT = Path(__file__).parent
sys.path.insert(0, str(BDH_ROOT))

# Add experiment code paths for dataloader
sys.path.insert(0, str(BDH_ROOT / "experiments/phase1_unified_convergence/code"))
sys.path.insert(0, str(BDH_ROOT / "experiments/phase2_grokking_study/code"))

from bdh import BDHConfig, BDH
from unified_multimodal_dataloader import UnifiedMultimodalDataLoader


class ActivationCapture:
    """Capture activations from specific layers during forward pass"""

    def __init__(self, model: BDH, capture_layers: List[int] = [0, 1, 2]):
        self.model = model
        self.capture_layers = capture_layers
        self.activations = defaultdict(list)  # layer_idx -> list of activations

    def _hook_fn(self, layer_idx: int):
        """Create hook function for specific layer"""
        def hook(module, input, output):
            # Capture the sparse activations after ReLU
            # In BDH: x_sparse = F.relu(x_latent)
            # Output shape: (B, nh, T, N)
            if isinstance(output, torch.Tensor):
                # Average over batch and time dimensions
                # Result: (nh, N) per sample
                act = output.detach().cpu()
                self.activations[layer_idx].append(act)
        return hook

    def register_hooks(self):
        """Register forward hooks on model"""
        # BDH doesn't have explicit layer modules
        # We'll need to modify the forward pass to capture activations
        # For now, we'll use a simpler approach: modify model temporarily
        pass

    def capture(self, x: torch.Tensor) -> Dict[int, torch.Tensor]:
        """Run forward pass and capture activations"""
        self.activations.clear()

        # We need to manually trace through BDH's forward pass
        # and capture x_sparse at each layer
        with torch.no_grad():
            activations = self._trace_forward(x)

        return activations

    def _trace_forward(self, idx: torch.Tensor) -> Dict[int, torch.Tensor]:
        """
        Manually trace through BDH forward pass to capture layer activations.

        Returns:
            Dict mapping layer_idx to sparse activations (after ReLU)
        """
        C = self.model.config
        B, T = idx.size()
        D = C.n_embd
        nh = C.n_head
        N = D * C.mlp_internal_dim_multiplier // nh

        x = self.model.embed(idx).unsqueeze(1)
        x = self.model.ln(x)  # B, 1, T, D

        layer_activations = {}

        for level in range(C.n_layer):
            # Encoder projection
            x_latent = x @ self.model.encoder

            # ReLU creates sparsity - THIS IS WHAT WE WANT TO CAPTURE
            x_sparse = F.relu(x_latent)  # B, nh, T, N

            if level in self.capture_layers:
                # Average over batch and time, keep (nh, N)
                # This gives us the activation pattern for this input
                layer_activations[level] = x_sparse.mean(dim=(0, 2))  # (nh, N)

            # Continue forward pass
            yKV = self.model.attn(Q=x_sparse, K=x_sparse, V=x)
            yKV = self.model.ln(yKV)

            y_latent = yKV @ self.model.encoder_v
            y_sparse = F.relu(y_latent)
            xy_sparse = x_sparse * y_sparse
            xy_sparse = self.model.drop(xy_sparse)

            yMLP = xy_sparse.transpose(1, 2).reshape(B, 1, T, N * nh) @ self.model.decoder
            y = self.model.ln(yMLP)
            x = self.model.ln(x + y)

        return layer_activations


def load_model(checkpoint_path: Path, device: str = 'cpu') -> Tuple[BDH, BDHConfig]:
    """Load BDH model from checkpoint"""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if 'config' in checkpoint:
        ckpt_config = checkpoint['config']

        # Handle nested 'model' key in config
        if 'model' in ckpt_config:
            model_config = ckpt_config['model']
        else:
            model_config = ckpt_config

        config = BDHConfig(
            vocab_size=model_config.get('vocab_size', 256),
            n_embd=model_config.get('n_embd', 1024),
            n_layer=model_config.get('n_layer', 16),
            n_head=model_config.get('n_head', 16),
            dropout=ckpt_config.get('dropout', 0.1),
            mlp_internal_dim_multiplier=ckpt_config.get('mlp_internal_dim_multiplier', 128),
        )
        state_dict_key = 'model_state_dict'
    elif 'model_state_dict' in checkpoint:
        # Phase 2 format: model_state_dict, config in separate file
        # Try to find config.json in the run directory
        run_dir = checkpoint_path.parent.parent  # checkpoints/ -> run_dir/
        config_path = run_dir / 'config.json'

        if config_path.exists():
            import json
            with open(config_path) as f:
                run_config = json.load(f)
            model_config = run_config['model']
            print(f"  Loaded config from {config_path}")
        else:
            raise ValueError(f"Phase 2 checkpoint requires config.json in {run_dir}")

        config = BDHConfig(
            vocab_size=model_config.get('vocab_size', 256),
            n_embd=model_config.get('n_embd', 1024),
            n_layer=model_config.get('n_layer', 16),
            n_head=model_config.get('n_head', 16),
            dropout=0.1,
            mlp_internal_dim_multiplier=128,
        )
        state_dict_key = 'model_state_dict'
    else:
        raise ValueError("Checkpoint must contain 'config' or 'model_state_dict' field")

    model = BDH(config)
    model.load_state_dict(checkpoint[state_dict_key])
    model = model.to(device)
    model.eval()

    return model, config


def collect_samples(dataloader: UnifiedMultimodalDataLoader,
                    n_samples_per_modality: int = 50) -> Dict[str, List[torch.Tensor]]:
    """
    Collect sample inputs from each modality.

    Returns:
        Dict mapping modality -> list of input tensors
    """
    samples = defaultdict(list)
    modality_counts = defaultdict(int)
    max_samples = n_samples_per_modality

    print(f"\nCollecting {n_samples_per_modality} samples per modality...", flush=True)

    attempts = 0
    max_attempts = n_samples_per_modality * 20

    while min(modality_counts.values(), default=0) < max_samples and attempts < max_attempts:
        x, y, modality = dataloader.get_batch()

        if modality_counts[modality] >= max_samples:
            attempts += 1
            continue

        samples[modality].append(x)
        modality_counts[modality] += 1
        attempts += 1

        if attempts % 10 == 0:
            print(f"  Progress ({attempts} attempts): {dict(modality_counts)}", flush=True)

    print(f"  Final counts: {dict(modality_counts)}", flush=True)
    return samples


def analyze_activations(activations: Dict[str, Dict[int, torch.Tensor]],
                       layer_idx: int = 0,
                       threshold: float = 0.01) -> Dict:
    """
    Analyze activation patterns across modalities.

    Args:
        activations: modality -> layer_idx -> activation tensor (nh, N)
        layer_idx: Which layer to analyze
        threshold: Activation threshold for "neuron is active"

    Returns:
        Analysis results dictionary
    """
    print(f"\n{'='*80}")
    print(f"LAYER {layer_idx} ANALYSIS")
    print(f"{'='*80}\n")

    # Flatten activations: (nh, N) -> (nh*N,) for easier analysis
    modality_activations = {}
    for modality, layer_acts in activations.items():
        if layer_idx in layer_acts:
            acts = layer_acts[layer_idx]  # (n_samples, nh, N)
            # Average across samples, then flatten
            avg_act = acts.mean(dim=0)  # (nh, N)
            modality_activations[modality] = avg_act.flatten()  # (nh*N,)

    # Find active neurons per modality
    active_neurons = {}
    for modality, acts in modality_activations.items():
        active = (acts > threshold).nonzero(as_tuple=True)[0].numpy()
        active_neurons[modality] = set(active)
        print(f"{modality:6s}: {len(active):5d} active neurons (>{threshold})")

    # Find union and intersection
    all_modalities = list(active_neurons.keys())
    if len(all_modalities) >= 2:
        union = set.union(*active_neurons.values())
        intersection = set.intersection(*active_neurons.values())

        print(f"\n{'='*60}")
        print(f"CROSS-MODAL OVERLAP")
        print(f"{'='*60}")
        print(f"Union (any modality):       {len(union):5d} neurons")
        print(f"Intersection (all):         {len(intersection):5d} neurons")
        print(f"Overlap ratio:              {len(intersection)/len(union)*100:.1f}%")

        # Pairwise overlaps
        print(f"\nPairwise overlaps:")
        for i, mod1 in enumerate(all_modalities):
            for mod2 in all_modalities[i+1:]:
                overlap = active_neurons[mod1] & active_neurons[mod2]
                union_pair = active_neurons[mod1] | active_neurons[mod2]
                jaccard = len(overlap) / len(union_pair) if union_pair else 0
                print(f"  {mod1:6s} ∩ {mod2:6s}: {len(overlap):4d} neurons (Jaccard: {jaccard:.3f})")

    return {
        'active_neurons': active_neurons,
        'modality_activations': modality_activations,
        'layer_idx': layer_idx,
    }


def visualize_vector_space(activations: Dict[str, torch.Tensor],
                          output_dir: Path,
                          layer_idx: int = 0):
    """
    Visualize the vector space structure using dimensionality reduction.

    Args:
        activations: modality -> flattened activation vector
        output_dir: Where to save plots
        layer_idx: Which layer this is from
    """
    print(f"\n{'='*80}")
    print(f"VECTOR SPACE VISUALIZATION (Layer {layer_idx})")
    print(f"{'='*80}\n")

    # Prepare data for visualization
    vectors = []
    labels = []
    modalities = []

    for modality, acts in activations.items():
        vectors.append(acts.numpy())
        labels.append(modality)
        modalities.append(modality)

    X = np.array(vectors)

    # PCA
    print("Running PCA...")
    pca = PCA(n_components=min(50, X.shape[0], X.shape[1]))
    X_pca = pca.fit_transform(X)

    print(f"  Explained variance (first 10 components): {pca.explained_variance_ratio_[:10].sum():.3f}")

    # t-SNE (if we have enough samples)
    if X.shape[0] >= 10:
        print("Running t-SNE...")
        tsne = TSNE(n_components=2, random_state=42, perplexity=min(5, X.shape[0]-1))
        X_tsne = tsne.fit_transform(X_pca[:, :10])  # Use first 10 PCs

        # Plot t-SNE
        plt.figure(figsize=(10, 8))
        colors = {'text': 'blue', 'image': 'red', 'audio': 'green'}
        for modality in set(modalities):
            mask = np.array(modalities) == modality
            plt.scatter(X_tsne[mask, 0], X_tsne[mask, 1],
                       c=colors.get(modality, 'gray'),
                       label=modality, alpha=0.6, s=100)

        plt.xlabel('t-SNE 1')
        plt.ylabel('t-SNE 2')
        plt.title(f'Cross-Modal Vector Space (Layer {layer_idx})')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(output_dir / f'layer{layer_idx}_tsne.png', dpi=150)
        print(f"  Saved: layer{layer_idx}_tsne.png")
        plt.close()

    # PCA variance plot
    plt.figure(figsize=(10, 6))
    plt.plot(np.cumsum(pca.explained_variance_ratio_), 'bo-')
    plt.xlabel('Number of Components')
    plt.ylabel('Cumulative Explained Variance')
    plt.title(f'PCA Variance (Layer {layer_idx})')
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0.95, color='r', linestyle='--', label='95% variance')
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_dir / f'layer{layer_idx}_pca_variance.png', dpi=150)
    print(f"  Saved: layer{layer_idx}_pca_variance.png")
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Cross-Modal Primitive Analysis')
    parser.add_argument('--checkpoint', type=str, required=True,
                       help='Path to model checkpoint')
    parser.add_argument('--datasets-root', type=str,
                       default='/home/todd/olympus/models/BDH/training-datasets',
                       help='Root directory for datasets')
    parser.add_argument('--output', type=str,
                       default='results/crossmodal_analysis',
                       help='Output directory for results')
    parser.add_argument('--n-samples', type=int, default=50,
                       help='Samples per modality')
    parser.add_argument('--device', type=str, default='cpu',
                       help='Device (cpu/cuda:0/cuda:1)')
    parser.add_argument('--layers', type=int, nargs='+', default=[0, 1, 2],
                       help='Which layers to analyze')
    args = parser.parse_args()

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"\n{'='*80}")
    print("CROSS-MODAL PRIMITIVE ANALYSIS")
    print(f"{'='*80}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Output: {output_dir}")
    print(f"Analyzing layers: {args.layers}")
    print(f"{'='*80}\n")

    # Load model
    print("Loading model...")
    model, config = load_model(Path(args.checkpoint), args.device)
    print(f"  Model: {config.n_layer} layers, {config.n_embd}D, {config.n_head} heads")
    print(f"  Sparse dimension: {config.n_embd * config.mlp_internal_dim_multiplier // config.n_head}")

    # Load dataloader
    print("\nLoading validation data...")
    dataloader = UnifiedMultimodalDataLoader(
        datasets_root=Path(args.datasets_root),
        batch_size=1,
        block_size=256,
        device=args.device,
        split='val',
        vocab_size=256
    )

    # Collect samples
    samples = collect_samples(dataloader, args.n_samples)

    # Capture activations for each modality
    print(f"\nCapturing activations...")
    capture = ActivationCapture(model, args.layers)

    all_activations = {}  # modality -> layer_idx -> list of activations

    for modality, sample_list in samples.items():
        print(f"\n  Processing {modality} samples...")
        modality_acts = defaultdict(list)

        for i, x in enumerate(sample_list):
            layer_acts = capture.capture(x)

            for layer_idx, acts in layer_acts.items():
                modality_acts[layer_idx].append(acts)

            if (i+1) % 10 == 0:
                print(f"    {i+1}/{len(sample_list)} samples processed")

        # Stack activations: list of (nh, N) -> (n_samples, nh, N)
        for layer_idx in modality_acts:
            modality_acts[layer_idx] = torch.stack(modality_acts[layer_idx])

        all_activations[modality] = dict(modality_acts)

    # Analyze each layer
    results = {}
    for layer_idx in args.layers:
        analysis = analyze_activations(all_activations, layer_idx)
        results[layer_idx] = analysis

        # Visualize if we have the data
        if 'modality_activations' in analysis:
            visualize_vector_space(
                analysis['modality_activations'],
                output_dir,
                layer_idx
            )

    # Save results
    results_file = output_dir / 'analysis_results.json'
    with open(results_file, 'w') as f:
        # Convert sets to lists for JSON (and ensure int type)
        json_results = {}
        for layer_idx, layer_results in results.items():
            json_results[str(layer_idx)] = {
                'active_neurons': {
                    mod: [int(n) for n in neurons]  # Convert numpy int64 to Python int
                    for mod, neurons in layer_results['active_neurons'].items()
                },
                'layer_idx': int(layer_idx),
            }
        json.dump(json_results, f, indent=2)

    print(f"\n{'='*80}")
    print(f"Analysis complete! Results saved to {output_dir}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
