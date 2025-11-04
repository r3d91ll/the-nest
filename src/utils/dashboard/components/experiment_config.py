"""
Experiment Configuration Loader

Dynamically loads experiment configuration from config.json files.
Provides default fallbacks for backward compatibility.
"""

import json
from pathlib import Path
from typing import Dict, Optional, Any


class ExperimentConfig:
    """
    Load and manage experiment configuration.

    Automatically detects model architecture, experiment metadata,
    and other settings from experiment's config.json file.
    """

    def __init__(self, experiment_dir: Path):
        """
        Initialize configuration from experiment directory.

        Args:
            experiment_dir: Path to experiment run directory containing config.json
        """
        self.experiment_dir = experiment_dir
        self.config_file = experiment_dir / "config.json"
        self.raw_config = self._load_config()

        # Extract model architecture
        self.model_config = self._extract_model_config()

        # Extract experiment metadata
        self.metadata = self._extract_metadata()

    def _load_config(self) -> Dict[str, Any]:
        """Load raw config.json file."""
        if not self.config_file.exists():
            print(f"⚠️  Config file not found: {self.config_file}")
            print("   Using default configuration")
            return self._default_config()

        try:
            with open(self.config_file, 'r') as f:
                return json.load(f)
        except json.JSONDecodeError as e:
            print(f"⚠️  Error parsing config.json: {e}")
            print("   Using default configuration")
            return self._default_config()

    def _extract_model_config(self) -> Dict[str, Any]:
        """
        Extract model architecture configuration.

        Returns:
            Dictionary with keys: n_layer, n_embd, n_head, vocab_size, block_size
        """
        # Check if config has a 'model' section
        if 'model' in self.raw_config:
            model_section = self.raw_config['model']
            return {
                'n_layer': model_section.get('n_layer', 6),
                'n_embd': model_section.get('n_embd', 256),
                'n_head': model_section.get('n_head', 4),
                'vocab_size': model_section.get('vocab_size', 256),
                'block_size': self.raw_config.get('block_size', 512)
            }

        # Fallback: check top-level config
        return {
            'n_layer': self.raw_config.get('n_layer', 6),
            'n_embd': self.raw_config.get('n_embd', 256),
            'n_head': self.raw_config.get('n_head', 4),
            'vocab_size': self.raw_config.get('vocab_size', 256),
            'block_size': self.raw_config.get('block_size', 512)
        }

    def _extract_metadata(self) -> Dict[str, Any]:
        """
        Extract experiment metadata.

        Returns:
            Dictionary with experiment name, version, hypothesis, etc.
        """
        return {
            'experiment': self.raw_config.get('experiment', 'Unknown Experiment'),
            'version': self.raw_config.get('version', '1.0'),
            'hypothesis': self.raw_config.get('hypothesis', 'No hypothesis provided'),
            'batch_size': self.raw_config.get('batch_size', 1),
            'learning_rate': self.raw_config.get('learning_rate', 1e-3),
            'max_iters': self.raw_config.get('max_iters', 100000),
        }

    def _default_config(self) -> Dict[str, Any]:
        """
        Provide default configuration for backward compatibility.

        Returns:
            Default configuration dictionary
        """
        return {
            'experiment': 'default_experiment',
            'version': '1.0',
            'model': {
                'n_layer': 6,
                'n_embd': 256,
                'n_head': 4,
                'vocab_size': 256
            },
            'block_size': 512,
            'batch_size': 1,
            'learning_rate': 1e-3
        }

    def get_model_summary(self) -> str:
        """
        Generate human-readable model summary.

        Returns:
            String describing model architecture
        """
        cfg = self.model_config
        params = self.estimate_parameters()

        return (
            f"{cfg['n_layer']} Layers × {cfg['n_embd']}D Embedding × {cfg['n_head']} Heads "
            f"({params/1e6:.0f}M params)"
        )

    def estimate_parameters(self) -> int:
        """
        Estimate total model parameters based on architecture.

        Returns:
            Estimated parameter count
        """
        cfg = self.model_config
        n_layer = cfg['n_layer']
        n_embd = cfg['n_embd']
        vocab_size = cfg['vocab_size']

        # Embedding parameters
        params_emb = vocab_size * n_embd

        # BDH-specific: encoder and decoder parameters
        # encoder: n_head × n_embd × N (where N = mlp_internal_dim_multiplier * n_embd / n_head)
        # decoder: n_head × N × n_embd
        # For simplicity, estimate based on typical mlp_internal_dim_multiplier = 128
        n_head = cfg['n_head']
        mlp_mult = 128
        N = mlp_mult * n_embd // n_head

        params_encoder = n_head * n_embd * N * 2  # encoder and encoder_v
        params_decoder = n_head * N * n_embd
        params_layer = params_encoder + params_decoder

        # Output head
        params_out = n_embd * vocab_size

        # Total (rough estimate - actual may vary)
        total = params_emb + (params_layer * n_layer) + params_out

        return total

    def get_level_names(self) -> Dict[int, str]:
        """
        Get curriculum level names if experiment uses curriculum.

        Returns:
            Dictionary mapping level numbers to names
        """
        if 'curriculum' in self.raw_config:
            curriculum = self.raw_config['curriculum']
            return {
                int(level): info['name']
                for level, info in curriculum.items()
            }

        # Default level names
        return {
            0: "Level 0: Foundations (Preschool)",
            1: "Level 1: Early Literacy (Kindergarten)",
            2: "Level 2: Elementary",
            3: "Level 3: Middle School",
            4: "Level 4: High School",
            5: "Level 5: College"
        }

    def __repr__(self) -> str:
        """String representation."""
        return f"ExperimentConfig({self.metadata['experiment']}, {self.get_model_summary()})"


def load_experiment_config(experiment_dir: Path) -> ExperimentConfig:
    """
    Convenience function to load experiment configuration.

    Args:
        experiment_dir: Path to experiment run directory

    Returns:
        ExperimentConfig instance
    """
    return ExperimentConfig(experiment_dir)
