"""
Checkpoint Analyzer - Optimized API for snapshot analysis

Provides lazy-loading, caching, and unified API for analyzing checkpoints.
Coordinates between visualization components without redundant I/O.

Usage:
    analyzer = CheckpointAnalyzer()
    figures = analyzer.analyze_checkpoint(checkpoint_path)
    # Returns dict with all visualization figures
"""

from pathlib import Path
from typing import Dict, Optional, Any, List
import sys
import dataclasses
import torch
import torch.nn as nn
from dash import html
import plotly.graph_objects as go

# Import BDH model (located in project root)
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent))
from bdh import BDH, BDHConfig

# Import pedagogy primitive from src/utils/ (same directory level as dashboard/)
utils_parent = Path(__file__).parent.parent.parent  # This is src/utils/
sys.path.insert(0, str(utils_parent))
import pedagogy_schema
PedagogyPrimitive = pedagogy_schema.PedagogyPrimitive
detect_pedagogy_from_checkpoint = pedagogy_schema.detect_pedagogy_from_checkpoint

from .live_viz_3d import BDH3DVisualizer
from .grokking_metrics import GrokkingMetricsVisualizer


class CheckpointAnalyzer:
    """
    Coordinator for checkpoint analysis with lazy loading and caching.

    Optimizations:
    - Loads checkpoints on-demand (not in constructor)
    - Caches loaded checkpoint to avoid redundant I/O
    - Extracts model config automatically from checkpoint
    - Reusable for multiple checkpoints without reinstantiation
    """

    def __init__(self, device: Optional[str] = None):
        """Initialize analyzer (no checkpoint loaded yet).

        Args:
            device: Device to load model on ('cuda', 'cpu', or None for auto-detect)
        """
        self._current_checkpoint_path = None
        self._current_checkpoint = None
        self._model_config = None
        self._current_model = None  # Cached model instance
        self._pedagogy = None  # Pedagogy primitive (training strategy)
        self._last_error = None  # Track last error for debugging

        # Device detection
        if device is None:
            self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        else:
            self.device = torch.device(device)

        print(f"📍 CheckpointAnalyzer initialized on device: {self.device}")

        # Visualization components (reusable)
        self.grokking_viz = GrokkingMetricsVisualizer()

    def analyze_checkpoint(self, checkpoint_path: Path) -> Dict[str, Any]:
        """
        Analyze a checkpoint and return all available visualizations.

        Args:
            checkpoint_path: Path to .pt checkpoint file

        Returns:
            Dictionary containing:
                - 'architecture_3d': Plotly figure of 3D architecture
                - 'model_config': Extracted model configuration
                - 'checkpoint_info': Metadata about checkpoint
                - 'error': Error message if loading failed (optional)
        """
        # Load checkpoint if needed (lazy loading + caching)
        if not self._load_checkpoint_if_needed(checkpoint_path):
            error_msg = f"Failed to load checkpoint: {checkpoint_path}"
            if self._last_error:
                error_msg += f"\n\nError details: {self._last_error}"
            return {
                'error': error_msg,
                'architecture_3d': self._create_error_figure("Checkpoint load failed")
            }

        result = {
            'checkpoint_info': self._extract_checkpoint_info(),
            'model_config': self._model_config,
            'pedagogy': self._pedagogy,  # Training strategy (Layer 0 constraint, curriculum, etc.)
            'model_loaded': self._current_model is not None,
            'device': str(self.device),
        }

        # Add model information if model is loaded
        if self._current_model is not None:
            total_params = sum(p.numel() for p in self._current_model.parameters())
            result['model_info'] = {
                'total_parameters': total_params,
                'size_mb': total_params * 4 / (1024 ** 2),  # float32
                'device': str(self.device),
            }

        # Generate visualizations
        try:
            result['architecture_3d'] = self._create_architecture_viz()
        except Exception as e:
            result['architecture_3d'] = self._create_error_figure(f"Architecture viz error: {e}")

        try:
            result['grokking_metrics'] = self._create_grokking_metrics_viz()
        except Exception as e:
            result['grokking_metrics'] = self._create_error_figure(f"Grokking metrics error: {e}")

        try:
            result['layer_activations'] = self._create_layer_activations_viz()
        except Exception as e:
            result['layer_activations'] = self._create_error_figure(f"Layer activations error: {e}")

        try:
            result['attention_flow'] = self._create_attention_flow_viz()
        except Exception as e:
            result['attention_flow'] = self._create_error_figure(f"Attention flow error: {e}")

        try:
            result['neuron_details'] = self._create_neuron_details_viz()
        except Exception as e:
            result['neuron_details'] = self._create_error_figure(f"Neuron details error: {e}")

        return result

    def _load_checkpoint_if_needed(self, checkpoint_path: Path) -> bool:
        """
        Load checkpoint only if it's different from currently loaded one.

        Args:
            checkpoint_path: Path to checkpoint file

        Returns:
            True if checkpoint is loaded (either cached or freshly loaded)
        """
        # Already loaded this checkpoint?
        if self._current_checkpoint_path == checkpoint_path and self._current_checkpoint is not None:
            self._last_error = None  # Clear error on successful cache hit
            return True

        # Load new checkpoint
        try:
            # Use weights_only=False for our own trusted checkpoints (contains numpy objects)
            # PyTorch 2.6 changed default to weights_only=True for security
            self._current_checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
            self._current_checkpoint_path = checkpoint_path
            self._model_config = self._extract_model_config()

            # Extract pedagogy primitive (training strategy)
            run_dir = checkpoint_path.parent.parent  # Go up from checkpoints/ to run dir
            self._pedagogy = detect_pedagogy_from_checkpoint(self._current_checkpoint, run_dir)
            print(f"📚 Pedagogy detected: {self._pedagogy.name}")
            if self._pedagogy.layer0_constraint.enabled:
                print(f"   ✓ Layer 0 constraint: {self._pedagogy.layer0_constraint.center_neurons} center neurons ({self._pedagogy.layer0_constraint.strategy})")
            else:
                print(f"   ✗ No Layer 0 constraint")

            # Instantiate and load model
            if not self._instantiate_model():
                return False

            self._last_error = None  # Clear error on success
            return True
        except Exception as e:
            # Capture detailed error message
            import traceback
            error_detail = f"{type(e).__name__}: {str(e)}"
            self._last_error = error_detail
            print(f"❌ Checkpoint load error: {error_detail}")
            print(traceback.format_exc())  # Print full traceback to logs
            self._current_checkpoint = None
            self._current_checkpoint_path = None
            self._model_config = None
            self._current_model = None
            return False

    def _extract_model_config(self) -> Dict[str, int]:
        """
        Extract model configuration from loaded checkpoint.

        Returns:
            Dictionary with n_layer, n_embd, n_head, vocab_size, etc.
        """
        if not self._current_checkpoint:
            return self._default_model_config()

        # Try to get config from checkpoint metadata
        config = self._current_checkpoint.get('config', {})
        model_config = self._current_checkpoint.get('model_config', config)

        # Convert BDHConfig dataclass to dict if needed
        if isinstance(model_config, BDHConfig):
            model_config = dataclasses.asdict(model_config)

        # If config exists and has values, use it
        if model_config and isinstance(model_config, dict) and any(k in model_config for k in ['n_layer', 'n_embd', 'vocab_size']):
            return {
                'n_layer': model_config.get('n_layer', 16),
                'n_embd': model_config.get('n_embd', 1024),
                'n_head': model_config.get('n_head', 16),
                'vocab_size': model_config.get('vocab_size', 50257),
                'block_size': model_config.get('block_size', 1024),
                'mlp_internal_dim_multiplier': model_config.get('mlp_internal_dim_multiplier', 4),
                'layer0_constraint_enabled': model_config.get('layer0_constraint_enabled', True),
                'layer0_strategy': model_config.get('layer0_strategy', 'spiral'),
                'dropout': model_config.get('dropout', 0.1)
            }

        # Fallback: Infer config from state_dict
        print("⚠️  No config found in checkpoint, inferring from state_dict")
        return self._infer_config_from_state_dict()

    def _infer_config_from_state_dict(self) -> Dict[str, int]:
        """
        Infer model configuration from state_dict tensor shapes.

        This is used when checkpoints don't have explicit config saved.
        Works for BDH architecture by analyzing tensor shapes.

        Returns:
            Dictionary with inferred n_layer, n_embd, vocab_size, etc.
        """
        if not self._current_checkpoint or 'model_state_dict' not in self._current_checkpoint:
            print("⚠️  No state_dict found, using defaults")
            return self._default_model_config()

        state_dict = self._current_checkpoint['model_state_dict']

        # Infer from embed.weight: [vocab_size, n_embd]
        if 'embed.weight' in state_dict:
            vocab_size, n_embd = state_dict['embed.weight'].shape
            print(f"   Inferred vocab_size={vocab_size}, n_embd={n_embd} from embed.weight")
        else:
            vocab_size, n_embd = 50257, 1024  # defaults
            print("   Using default vocab_size and n_embd")

        # Infer from encoder: [n_head, n_embd, N]
        # In BDH: N = mlp_internal_dim_multiplier * n_embd // n_head
        # Therefore: mlp_internal_dim_multiplier = N * n_head // n_embd
        if 'encoder' in state_dict:
            encoder_shape = state_dict['encoder'].shape
            n_head = encoder_shape[0]  # BDH encoder: [n_head, n_embd, N]
            N = encoder_shape[2]
            mlp_internal_dim_multiplier = N * n_head // n_embd
            print(f"   Inferred n_head={n_head}, mlp_multiplier={mlp_internal_dim_multiplier} from encoder")
            print(f"      (encoder shape: {encoder_shape}, N={N})")
        else:
            n_head = 16
            mlp_internal_dim_multiplier = 4
            print("   Using default n_head and mlp_multiplier")

        # n_layer: BDH doesn't have transformer layers in the checkpoint
        # Count transformer.X blocks if they exist, otherwise n_layer = n_head
        transformer_keys = [k for k in state_dict.keys() if 'transformer.' in k]
        if transformer_keys:
            # Extract layer indices from transformer.X.something keys
            layer_indices = set()
            for key in transformer_keys:
                parts = key.split('.')
                for i, part in enumerate(parts):
                    if part == 'transformer' and i+1 < len(parts) and parts[i+1].isdigit():
                        layer_indices.add(int(parts[i+1]))
            n_layer = len(layer_indices)
            print(f"   Found {n_layer} transformer layers")
        else:
            # No transformer stack, treat as single-layer (or use n_head as proxy)
            n_layer = n_head
            print(f"   No transformer layers found, setting n_layer={n_layer}")

        # block_size: try to infer from attn.freqs or decoder shape
        block_size = 1024  # default
        if 'attn.freqs' in state_dict:
            freqs_shape = state_dict['attn.freqs'].shape
            if len(freqs_shape) >= 4:
                block_size = freqs_shape[3]
                print(f"   Inferred block_size={block_size} from attn.freqs")

        return {
            'n_layer': n_layer,
            'n_embd': n_embd,
            'n_head': n_head,
            'vocab_size': vocab_size,
            'block_size': block_size,
            'mlp_internal_dim_multiplier': mlp_internal_dim_multiplier
        }

    def _default_model_config(self) -> Dict[str, int]:
        """Default model config for fallback."""
        return {
            'n_layer': 16,
            'n_embd': 1024,
            'n_head': 16,
            'vocab_size': 50257,
            'block_size': 1024,
            'mlp_internal_dim_multiplier': 4
        }

    def _extract_checkpoint_info(self) -> Dict[str, Any]:
        """
        Extract metadata from checkpoint.

        Returns:
            Dictionary with iteration, epoch, loss, etc.
        """
        if not self._current_checkpoint:
            return {}

        return {
            'iteration': self._current_checkpoint.get('iteration', 'Unknown'),
            'epoch': self._current_checkpoint.get('epoch', 'Unknown'),
            'best_val_loss': self._current_checkpoint.get('best_val_loss', 'N/A'),
            'train_loss': self._current_checkpoint.get('train_loss', 'N/A'),
        }

    def _create_architecture_viz(self) -> go.Figure:
        """
        Create 3D architecture visualization.

        Note: This doesn't require checkpoint weights, only model config and pedagogy.
        Uses BDH3DVisualizer with pedagogy to correctly show Layer 0 constraint (if enabled).
        """
        # Create visualizer with model config and pedagogy
        viz = BDH3DVisualizer(
            checkpoint_path=None,
            model_config=self._model_config,
            pedagogy=self._pedagogy
        )
        return viz.create_architecture_3d()

    def _instantiate_model(self) -> bool:
        """
        Instantiate BDH model from config and load weights.

        Returns:
            True if model instantiation and weight loading succeeded
        """
        try:
            # Create BDHConfig from extracted model config
            config = BDHConfig(
                n_layer=self._model_config['n_layer'],
                n_embd=self._model_config['n_embd'],
                n_head=self._model_config['n_head'],
                vocab_size=self._model_config['vocab_size'],
                mlp_internal_dim_multiplier=self._model_config['mlp_internal_dim_multiplier'],
                dropout=self._model_config.get('dropout', 0.1),
                layer0_constraint_enabled=self._model_config.get('layer0_constraint_enabled', True),
                layer0_strategy=self._model_config.get('layer0_strategy', 'spiral')
            )

            # Instantiate model
            print(f"📦 Instantiating BDH model: {self._model_config['n_layer']} layers, "
                  f"{self._model_config['n_embd']} embd dim")
            model = BDH(config)

            # Load state_dict
            if 'model_state_dict' in self._current_checkpoint:
                model.load_state_dict(self._current_checkpoint['model_state_dict'])
            elif 'model' in self._current_checkpoint:
                model.load_state_dict(self._current_checkpoint['model'])
            else:
                print("⚠️  No model_state_dict found in checkpoint, using uninitialized weights")

            # Move to device and set eval mode
            model = model.to(self.device)
            model.eval()

            # Get model size
            total_params = sum(p.numel() for p in model.parameters())
            total_mb = total_params * 4 / (1024 ** 2)  # Assuming float32

            print(f"✅ Model loaded on {self.device}")
            print(f"   Parameters: {total_params:,} ({total_mb:.1f} MB)")

            self._current_model = model
            return True

        except Exception as e:
            import traceback
            error_detail = f"{type(e).__name__}: {str(e)}"
            self._last_error = f"Model instantiation failed: {error_detail}"
            print(f"❌ Model instantiation error: {error_detail}")
            print(traceback.format_exc())
            self._current_model = None
            return False

    def get_model(self) -> Optional[nn.Module]:
        """
        Get the currently loaded model (if any).

        Returns:
            The loaded BDH model, or None if no checkpoint is loaded
        """
        return self._current_model

    def _create_grokking_metrics_viz(self) -> go.Figure:
        """
        Create grokking metrics visualization using checkpoint data.

        Returns:
            Plotly figure showing grokking criteria status
        """
        if not self._current_checkpoint:
            return self._create_error_figure("No checkpoint loaded")

        # Extract grokking data
        grokking_score = self._current_checkpoint.get('grokking_score', 0)
        grokking_criteria = self._current_checkpoint.get('grokking_criteria', {})

        # Use existing grokking visualizer
        criteria_status = {
            'Gap Collapse': grokking_criteria.get('gap_collapse', False),
            'Plateau→Drop': grokking_criteria.get('plateau_drop', False),
            'Sustained Improvement': grokking_criteria.get('sustained_improvement', False),
            'Cross-Modal Transfer': grokking_criteria.get('cross_modal_transfer', False),
            'Statistical Stability': grokking_criteria.get('statistical_stability', False),
        }

        # Create bar chart showing criteria status
        fig = go.Figure()

        criteria_names = list(criteria_status.keys())
        criteria_values = [1 if v else 0 for v in criteria_status.values()]
        criteria_colors = ['#00cc00' if v else '#cc0000' for v in criteria_status.values()]

        fig.add_trace(go.Bar(
            x=criteria_names,
            y=criteria_values,
            marker_color=criteria_colors,
            text=[f"{'✓ MET' if v else '✗ NOT MET'}" for v in criteria_status.values()],
            textposition='inside',
            textfont=dict(color='white', size=14, family='Arial Black'),
            hovertemplate='%{x}<br>Status: %{text}<extra></extra>'
        ))

        # Add score annotation
        score_text = f"<b>GROKKING SCORE: {grokking_score}/5</b>"
        if grokking_score >= 3:
            score_color = '#00cc00'
            status = "✓ GROKKING DETECTED!"
        elif grokking_score >= 2:
            score_color = '#ff9900'
            status = "Approaching grokking..."
        else:
            score_color = '#cc0000'
            status = "Monitoring for grokking..."

        fig.update_layout(
            title=dict(
                text=f"{score_text}<br><sub>{status}</sub>",
                x=0.5,
                xanchor='center',
                font=dict(size=20, color=score_color)
            ),
            xaxis_title="Grokking Criteria",
            yaxis_title="Status",
            yaxis=dict(
                tickmode='array',
                tickvals=[0, 1],
                ticktext=['Not Met', 'Met'],
                range=[-0.1, 1.2]
            ),
            template='plotly_white',
            height=500,
            showlegend=False
        )

        return fig

    def _create_layer_activations_viz(self) -> go.Figure:
        """
        Create layer activations visualization.

        For now, shows weight statistics from checkpoint.
        Future: Run sample data through model to capture actual activations.

        Returns:
            Plotly figure showing layer-wise activation statistics
        """
        if not self._current_checkpoint or 'model_state_dict' not in self._current_checkpoint:
            return self._create_error_figure("No model state_dict available")

        state_dict = self._current_checkpoint['model_state_dict']

        # Analyze weight statistics from state_dict
        layer_stats = {}
        for key, tensor in state_dict.items():
            if 'weight' in key or key in ['encoder', 'encoder_v', 'decoder']:
                # Compute statistics
                layer_stats[key] = {
                    'mean': float(tensor.mean().item()),
                    'std': float(tensor.std().item()),
                    'min': float(tensor.min().item()),
                    'max': float(tensor.max().item()),
                }

        # Create visualization
        from plotly.subplots import make_subplots
        fig = make_subplots(rows=1, cols=2, subplot_titles=('Weight Means', 'Weight Std Dev'))

        layer_names = list(layer_stats.keys())
        means = [layer_stats[k]['mean'] for k in layer_names]
        stds = [layer_stats[k]['std'] for k in layer_names]

        fig.add_trace(
            go.Bar(x=layer_names, y=means, name='Mean', marker_color='#3498db'),
            row=1, col=1
        )

        fig.add_trace(
            go.Bar(x=layer_names, y=stds, name='Std Dev', marker_color='#e74c3c'),
            row=1, col=2
        )

        fig.update_layout(
            title="Layer Weight Statistics (from checkpoint)",
            template='plotly_white',
            height=500,
            showlegend=False
        )

        fig.update_xaxes(tickangle=45)

        return fig

    def _create_attention_flow_viz(self) -> go.Figure:
        """
        Create attention flow visualization.

        For BDH, visualize encoder/decoder relationships.

        Returns:
            Plotly figure showing attention/connectivity patterns
        """
        if not self._current_checkpoint or 'model_state_dict' not in self._current_checkpoint:
            return self._create_error_figure("No model state_dict available")

        state_dict = self._current_checkpoint['model_state_dict']

        # For BDH, analyze encoder connectivity
        if 'encoder' in state_dict:
            encoder = state_dict['encoder']  # [n_head, n_embd, N]

            # Compute attention-like connectivity strength per head
            head_strengths = []
            for head_idx in range(encoder.shape[0]):
                head_weights = encoder[head_idx]
                strength = float(head_weights.abs().mean().item())
                head_strengths.append(strength)

            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=[f"Head {i}" for i in range(len(head_strengths))],
                y=head_strengths,
                marker_color='#9b59b6',
                text=[f"{s:.4f}" for s in head_strengths],
                textposition='outside'
            ))

            fig.update_layout(
                title="Encoder Connectivity Strength by Head",
                xaxis_title="Attention Head",
                yaxis_title="Mean Absolute Weight",
                template='plotly_white',
                height=500
            )

            return fig
        else:
            return self._create_error_figure("No encoder weights found")

    def _create_neuron_details_viz(self) -> go.Figure:
        """
        Create neuron-level details visualization.

        Shows distribution of neuron weights and activation potential.

        Returns:
            Plotly figure showing neuron-level statistics
        """
        if not self._current_checkpoint or 'model_state_dict' not in self._current_checkpoint:
            return self._create_error_figure("No model state_dict available")

        state_dict = self._current_checkpoint['model_state_dict']

        # Analyze embed layer neuron weights
        if 'embed.weight' in state_dict:
            embed_weights = state_dict['embed.weight']  # [vocab_size, n_embd]

            # Compute per-neuron statistics across vocabulary
            neuron_means = embed_weights.mean(dim=0).numpy()  # [n_embd]
            neuron_stds = embed_weights.std(dim=0).numpy()  # [n_embd]

            from plotly.subplots import make_subplots
            fig = make_subplots(
                rows=2, cols=1,
                subplot_titles=('Neuron Activation Means', 'Neuron Activation Variability (Std Dev)')
            )

            # Top plot: means
            fig.add_trace(
                go.Scatter(
                    x=list(range(len(neuron_means))),
                    y=neuron_means,
                    mode='lines',
                    name='Mean',
                    line=dict(color='#3498db', width=1)
                ),
                row=1, col=1
            )

            # Bottom plot: std devs
            fig.add_trace(
                go.Scatter(
                    x=list(range(len(neuron_stds))),
                    y=neuron_stds,
                    mode='lines',
                    name='Std Dev',
                    line=dict(color='#e74c3c', width=1)
                ),
                row=2, col=1
            )

            fig.update_layout(
                title=f"Embedding Layer Neuron Statistics ({len(neuron_means)} neurons)",
                template='plotly_white',
                height=600,
                showlegend=False
            )

            fig.update_xaxes(title_text="Neuron Index", row=2, col=1)
            fig.update_yaxes(title_text="Mean Activation", row=1, col=1)
            fig.update_yaxes(title_text="Std Dev", row=2, col=1)

            return fig
        else:
            return self._create_error_figure("No embed.weight found")

    def _create_error_figure(self, message: str) -> go.Figure:
        """Create placeholder figure with error message."""
        fig = go.Figure()
        fig.add_annotation(
            text=message,
            xref="paper", yref="paper",
            x=0.5, y=0.5, showarrow=False,
            font=dict(size=16, color='red')
        )
        fig.update_layout(
            title="Visualization Error",
            template='plotly_white',
            height=400
        )
        return fig


# Convenience function for quick analysis
def analyze_checkpoint(checkpoint_path: Path) -> Dict[str, Any]:
    """
    Quick function to analyze a checkpoint without managing analyzer instance.

    Args:
        checkpoint_path: Path to checkpoint file

    Returns:
        Analysis results dict (see CheckpointAnalyzer.analyze_checkpoint)
    """
    analyzer = CheckpointAnalyzer()
    return analyzer.analyze_checkpoint(checkpoint_path)
