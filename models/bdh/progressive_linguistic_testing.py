"""
Progressive Linguistic Testing for BDH Layer Training

Tests linguistic law emergence layer-by-layer during progressive training.
Validates foundation quality (Layers 0-2) before training reasoning layers.

Key Innovation: Test compositional learning WITHOUT requiring sentence generation.

Usage:
    # Test checkpoint foundation quality
    tester = ProgressiveLinguisticTester(model, config)
    results = tester.assess_foundation_quality()

    # Compare 85 vs 256 constraint
    comparison = compare_constraint_effects(
        l0_checkpoint='checkpoints/L0_85/checkpoint_10k.pt',
        control_checkpoint='checkpoints/control_256/checkpoint_10k.pt'
    )

Research Question:
    Does 85-character constraint → better linguistic structure than 256?
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional
from pathlib import Path
from dataclasses import dataclass
import json

from linguistic_laws import LinguisticLawsAnalyzer, LinguisticLawsConfig


@dataclass
class LayerTestConfig:
    """Configuration for layer-wise linguistic testing."""
    num_words_sample: int = 1000       # Quick tests
    num_words_full: int = 10000        # Full analysis
    temperature: float = 1.0           # Generation temperature
    num_stability_runs: int = 5        # Runs for stability check

    # Thresholds for "natural" classification
    zipf_alpha_range: Tuple[float, float] = (0.9, 1.1)
    brevity_corr_range: Tuple[float, float] = (-0.7, -0.3)
    menzerath_beta_range: Tuple[float, float] = (0.3, 0.5)


class ProgressiveLinguisticTester:
    """
    Tests linguistic law emergence across progressive layer training.

    Tests which laws appear at each layer combination:
    - Layer 0 only: No laws (just characters)
    - Layer 1 only: Weak Brevity (syllable patterns)
    - Layer 2 only: Weak Zipf (word frequencies)
    - Layers 0+1: Brevity (character→syllable efficiency)
    - Layers 1+2: Zipf + Brevity (words with frequency)
    - Layers 0+1+2: ALL THREE (full compositional structure)
    """

    def __init__(
        self,
        model: torch.nn.Module,
        config: LayerTestConfig = None
    ):
        self.model = model
        self.config = config or LayerTestConfig()

        # Initialize linguistic analyzer
        ling_config = LinguisticLawsConfig(
            min_frequency=3,
            save_plots=True,
            output_dir=Path("linguistic_analysis")
        )
        self.analyzer = LinguisticLawsAnalyzer(ling_config)

    def generate_word_corpus(
        self,
        n_words: int,
        active_layers: Optional[List[int]] = None,
        temperature: float = None
    ) -> str:
        """
        Generate corpus of words using specified layers.

        Args:
            n_words: Number of words to generate
            active_layers: Which layers to use (None = all layers)
            temperature: Sampling temperature (None = use config)

        Returns:
            String corpus of space-separated words
        """
        if temperature is None:
            temperature = self.config.temperature

        words = []
        self.model.eval()

        with torch.no_grad():
            for _ in range(n_words):
                # Generate a single word (or short sequence)
                word = self._generate_single_word(
                    active_layers=active_layers,
                    temperature=temperature
                )
                if word:
                    words.append(word)

        return " ".join(words)

    def _generate_single_word(
        self,
        active_layers: Optional[List[int]] = None,
        temperature: float = 1.0,
        max_length: int = 15
    ) -> str:
        """
        Generate a single word.

        This is a simplified generator - in practice, you'd use model.generate()
        with layer masking or early stopping.
        """
        # Placeholder: In real implementation, this would:
        # 1. Start with a random character or BOS token
        # 2. Generate character-by-character
        # 3. Stop at space/punctuation or max_length
        # 4. Use only specified active_layers if provided

        # For now, return placeholder
        # TODO: Implement layer-masked generation
        return "placeholder_word"

    def test_layer_combination(
        self,
        active_layers: List[int],
        n_words: int = None
    ) -> Dict[str, float]:
        """
        Test linguistic laws for a specific layer combination.

        Args:
            active_layers: List of layer indices to activate
            n_words: Number of words to generate (None = use config)

        Returns:
            Dict with linguistic metrics for this layer combination
        """
        if n_words is None:
            n_words = self.config.num_words_sample

        # Generate corpus using only these layers
        corpus = self.generate_word_corpus(
            n_words=n_words,
            active_layers=active_layers
        )

        # Analyze linguistic properties
        metrics = self.analyzer.analyze_text(corpus)

        # Add layer info
        metrics['active_layers'] = active_layers
        metrics['num_layers_active'] = len(active_layers)

        return metrics

    def test_all_layer_combinations(self) -> Dict[str, Dict]:
        """
        Test all relevant layer combinations for progressive training.

        Returns:
            Dict mapping layer combination to linguistic metrics
        """
        combinations = [
            [0],          # Layer 0 only (characters)
            [1],          # Layer 1 only (syllables)
            [2],          # Layer 2 only (words)
            [0, 1],       # Layers 0+1 (char→syllable)
            [1, 2],       # Layers 1+2 (syllable→word)
            [0, 1, 2],    # All foundation layers
        ]

        results = {}

        for layers in combinations:
            layer_key = "L" + "_".join(map(str, layers))
            print(f"Testing layers {layers}...")

            metrics = self.test_layer_combination(
                active_layers=layers,
                n_words=self.config.num_words_full
            )

            results[layer_key] = metrics

        return results

    def assess_foundation_quality(self) -> Dict[str, any]:
        """
        Comprehensive linguistic assessment of foundation layers (0-2).

        This is the main entry point for checkpoint quality testing.

        Returns:
            Dict with:
                - linguistic_score: Overall quality (0-1)
                - layer_specialization: How well layers specialize
                - stability: Consistency across runs
                - detailed_laws: Full linguistic law metrics
                - layer_contributions: Metrics for each layer combo
        """
        print("Assessing foundation linguistic quality...")

        # Test 1: Generate word corpus from full foundation (L0+L1+L2)
        print("  Generating word corpus...")
        corpus = self.generate_word_corpus(
            n_words=self.config.num_words_full,
            active_layers=[0, 1, 2]
        )

        # Test 2: Analyze linguistic laws
        print("  Analyzing linguistic laws...")
        laws = self.analyzer.analyze_text(corpus)
        validation = self.analyzer.validate_naturalness(laws)

        # Test 3: Layer-wise contribution
        print("  Testing layer combinations...")
        layer_contributions = self.test_all_layer_combinations()

        # Test 4: Stability over multiple runs
        print("  Testing stability...")
        stability_scores = []
        for run in range(self.config.num_stability_runs):
            run_corpus = self.generate_word_corpus(
                n_words=1000,
                active_layers=[0, 1, 2]
            )
            run_laws = self.analyzer.analyze_text(run_corpus)
            stability_scores.append(run_laws['zipf_zipf_alpha_words'])

        stability = 1.0 - np.std(stability_scores) if stability_scores else 0.0

        # Composite scoring
        linguistic_score = self._calculate_linguistic_score(laws, validation)
        layer_specialization = self._measure_layer_specialization(layer_contributions)

        results = {
            'linguistic_score': linguistic_score,
            'layer_specialization': layer_specialization,
            'stability': stability,
            'detailed_laws': laws,
            'validation': validation,
            'layer_contributions': layer_contributions,
        }

        return results

    def _calculate_linguistic_score(
        self,
        laws: Dict[str, float],
        validation: Dict[str, bool]
    ) -> float:
        """
        Calculate overall linguistic quality score (0-1).

        Combines Zipf, Brevity, and Menzerath into single metric.
        """
        # Get individual law scores
        zipf_alpha = laws.get('zipf_zipf_alpha_words', 0.0)
        brevity_corr = laws.get('brevity_brevity_correlation_words', 0.0)
        menzerath_beta = laws.get('menzerath_menzerath_beta', 0.0)

        # Score each law (1.0 = perfect, 0.0 = far from natural)
        zipf_score = 1.0 - abs(zipf_alpha - 1.0)  # Target: 1.0
        brevity_score = 1.0 - abs(abs(brevity_corr) - 0.55) / 0.55  # Target: -0.55
        menzerath_score = 1.0 - abs(menzerath_beta - 0.4) / 0.4  # Target: 0.4

        # Clip to [0, 1]
        zipf_score = max(0.0, min(1.0, zipf_score))
        brevity_score = max(0.0, min(1.0, brevity_score))
        menzerath_score = max(0.0, min(1.0, menzerath_score))

        # Weighted average (Zipf is most important)
        overall = (0.5 * zipf_score +
                  0.3 * brevity_score +
                  0.2 * menzerath_score)

        return overall

    def _measure_layer_specialization(
        self,
        layer_contributions: Dict[str, Dict]
    ) -> float:
        """
        Measure how well layers specialize for different linguistic tasks.

        Expected pattern:
        - L0 alone: No laws (0.0)
        - L1 alone: Weak Brevity (0.3)
        - L2 alone: Weak Zipf (0.3)
        - L0+L1: Strong Brevity (0.6)
        - L1+L2: Strong Zipf + Brevity (0.8)
        - L0+L1+L2: All laws (1.0)

        Returns:
            Score 0-1 where higher = better specialization
        """
        # Check if expected progression exists
        scores = []

        # L0 alone should have NO laws
        l0_only = layer_contributions.get('L0', {})
        l0_natural = l0_only.get('linguistic_is_natural', False)
        scores.append(0.0 if l0_natural else 1.0)  # Should NOT be natural

        # L0+L1+L2 should have ALL laws
        l012 = layer_contributions.get('L0_1_2', {})
        l012_natural = l012.get('linguistic_is_natural', False)
        scores.append(1.0 if l012_natural else 0.0)  # Should be natural

        # Average specialization score
        return np.mean(scores) if scores else 0.0


def compare_constraint_effects(
    l0_checkpoint: Path,
    control_checkpoint: Path,
    config: LayerTestConfig = None
) -> Dict[str, any]:
    """
    Compare linguistic quality between 85-char and 256-char constraints.

    Tests hypothesis: 85-char constraint → better linguistic structure

    Args:
        l0_checkpoint: Path to L0 (85-char constraint) checkpoint
        control_checkpoint: Path to Control (256-char) checkpoint
        config: Testing configuration

    Returns:
        Comparison dict with improvements and winner determination
    """
    if config is None:
        config = LayerTestConfig()

    results = {
        'L0_85char': {},
        'control_256char': {}
    }

    # Load and test L0 model
    print(f"Testing L0 (85-char) checkpoint: {l0_checkpoint}")
    l0_model = torch.load(l0_checkpoint)
    l0_tester = ProgressiveLinguisticTester(l0_model, config)
    results['L0_85char'] = l0_tester.assess_foundation_quality()

    # Load and test Control model
    print(f"Testing Control (256-char) checkpoint: {control_checkpoint}")
    control_model = torch.load(control_checkpoint)
    control_tester = ProgressiveLinguisticTester(control_model, config)
    results['control_256char'] = control_tester.assess_foundation_quality()

    # Statistical comparison
    comparison = {
        'zipf_improvement': _compare_metric(
            'zipf_zipf_alpha_words',
            results,
            target=1.0
        ),
        'brevity_improvement': _compare_metric(
            'brevity_brevity_correlation_words',
            results,
            target=-0.55
        ),
        'menzerath_improvement': _compare_metric(
            'menzerath_menzerath_beta',
            results,
            target=0.4
        ),
        'overall_score_improvement': (
            results['L0_85char']['linguistic_score'] -
            results['control_256char']['linguistic_score']
        ),
        'winner': _determine_winner(results)
    }

    return {
        'results': results,
        'comparison': comparison
    }


def _compare_metric(
    metric_key: str,
    results: Dict[str, Dict],
    target: float
) -> Dict[str, float]:
    """Helper: Compare a specific metric between L0 and Control."""
    l0_value = results['L0_85char']['detailed_laws'].get(metric_key, 0.0)
    control_value = results['control_256char']['detailed_laws'].get(metric_key, 0.0)

    # Distance from target
    l0_distance = abs(l0_value - target)
    control_distance = abs(control_value - target)

    improvement = control_distance - l0_distance  # Positive = L0 better

    return {
        'L0_value': l0_value,
        'control_value': control_value,
        'target': target,
        'L0_distance': l0_distance,
        'control_distance': control_distance,
        'improvement': improvement,
        'improvement_pct': (improvement / control_distance * 100) if control_distance > 0 else 0.0
    }


def _determine_winner(results: Dict[str, Dict]) -> str:
    """Determine overall winner based on linguistic scores."""
    l0_score = results['L0_85char']['linguistic_score']
    control_score = results['control_256char']['linguistic_score']

    if l0_score > control_score + 0.05:
        return "L0_85char (significant)"
    elif l0_score > control_score:
        return "L0_85char (marginal)"
    elif control_score > l0_score + 0.05:
        return "control_256char (significant)"
    elif control_score > l0_score:
        return "control_256char (marginal)"
    else:
        return "tie"


# Example usage
if __name__ == '__main__':
    # Quick test
    print("Progressive Linguistic Testing Framework")
    print("=" * 60)

    # This would normally load a real checkpoint
    # model = load_checkpoint('path/to/checkpoint.pt')

    # tester = ProgressiveLinguisticTester(model)
    # results = tester.assess_foundation_quality()

    # print(f"Linguistic Score: {results['linguistic_score']:.3f}")
    # print(f"Stability: {results['stability']:.3f}")
    # print(f"Natural? {results['validation']['overall_natural']}")

    print("\nModule loaded successfully!")
    print("Use ProgressiveLinguisticTester to assess foundation quality.")
