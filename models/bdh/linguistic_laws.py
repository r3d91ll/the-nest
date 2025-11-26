"""
Linguistic Laws Metrics for BDH Models

Implements analysis based on fundamental laws of human language:
1. Zipf's Law: Frequency-rank distribution
2. Brevity Law (Zipf's Law of Abbreviation): Shorter = more frequent
3. Menzerath's Law: Longer constructs use shorter constituents

These laws reveal whether the model is learning natural language patterns
or just memorizing arbitrary associations.

References:
- Zipf, G. K. (1949). Human Behavior and the Principle of Least Effort
- Menzerath, P. (1954). Die Architektonik des deutschen Wortschatzes
- Piantadosi et al. (2011). Word lengths are optimized for efficient communication
"""

import numpy as np
import torch
from typing import Dict, List, Tuple, Optional
from collections import Counter, defaultdict
from dataclasses import dataclass
import matplotlib.pyplot as plt
from pathlib import Path


@dataclass
class LinguisticLawsConfig:
    """Configuration for linguistic analysis."""
    min_frequency: int = 5          # Minimum occurrences to analyze
    rank_bins: int = 100            # Number of bins for rank distribution
    length_bins: int = 20           # Max length to analyze
    save_plots: bool = True         # Generate visualizations
    output_dir: Optional[Path] = None


class ZipfAnalyzer:
    """
    Zipf's Law: Frequency-Rank Distribution

    Law: frequency(rank) ∝ 1/rank^α

    For natural language: α ≈ 1.0 (perfect Zipf)

    If α >> 1: Too sparse (few items dominate)
    If α << 1: Too uniform (no structure)
    """

    def __init__(self, config: LinguisticLawsConfig):
        self.config = config

    def analyze_distribution(
        self,
        items: List[str],
        item_type: str = "words"
    ) -> Dict[str, float]:
        """
        Analyze Zipf distribution of items (words, bigrams, etc.).

        Args:
            items: List of items (e.g., words from generated text)
            item_type: Type label for reporting

        Returns:
            Dict with metrics:
                - zipf_alpha: Exponent (should be ~1.0 for natural language)
                - r_squared: Fit quality
                - top_10_coverage: % of tokens covered by 10 most common items
                - top_100_coverage: % of tokens covered by 100 most common items
                - entropy: Shannon entropy (higher = more diverse)
        """
        # Count frequencies
        freq_counter = Counter(items)

        # Filter by minimum frequency
        freq_counter = {k: v for k, v in freq_counter.items()
                       if v >= self.config.min_frequency}

        if len(freq_counter) == 0:
            return self._empty_result()

        # Sort by frequency (descending)
        sorted_items = sorted(freq_counter.items(), key=lambda x: x[1], reverse=True)

        # Extract ranks and frequencies
        ranks = np.arange(1, len(sorted_items) + 1)
        frequencies = np.array([freq for _, freq in sorted_items])

        # Fit Zipf's law: log(freq) = -α * log(rank) + c
        log_ranks = np.log(ranks)
        log_freqs = np.log(frequencies)

        # Linear regression
        A = np.vstack([log_ranks, np.ones(len(log_ranks))]).T
        alpha, c = np.linalg.lstsq(A, log_freqs, rcond=None)[0]
        alpha = -alpha  # Convention: positive alpha

        # R-squared (fit quality)
        predicted = -alpha * log_ranks + c
        ss_res = np.sum((log_freqs - predicted) ** 2)
        ss_tot = np.sum((log_freqs - np.mean(log_freqs)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

        # Coverage metrics
        total_tokens = sum(frequencies)
        top_10_coverage = sum(frequencies[:10]) / total_tokens if len(frequencies) >= 10 else 1.0
        top_100_coverage = sum(frequencies[:100]) / total_tokens if len(frequencies) >= 100 else 1.0

        # Shannon entropy
        probs = frequencies / total_tokens
        entropy = -np.sum(probs * np.log2(probs))

        # Plot if requested
        if self.config.save_plots and self.config.output_dir:
            self._plot_zipf(ranks, frequencies, alpha, r_squared, item_type)

        return {
            'zipf_alpha': float(alpha),
            'zipf_r_squared': float(r_squared),
            'top_10_coverage': float(top_10_coverage),
            'top_100_coverage': float(top_100_coverage),
            'entropy': float(entropy),
            'unique_items': len(freq_counter),
            'total_tokens': int(total_tokens),
        }

    def _plot_zipf(self, ranks, frequencies, alpha, r_squared, item_type):
        """Generate Zipf distribution plot."""
        fig, ax = plt.subplots(figsize=(10, 6))

        # Log-log plot
        ax.loglog(ranks, frequencies, 'o', alpha=0.5, label='Observed')

        # Fitted line
        fitted = ranks[0] * (ranks / ranks[0]) ** (-alpha)
        ax.loglog(ranks, fitted, 'r-',
                 label=f"Zipf's Law (α={alpha:.2f}, R²={r_squared:.3f})")

        # Reference line (perfect Zipf, α=1.0)
        perfect_zipf = ranks[0] * (ranks / ranks[0]) ** (-1.0)
        ax.loglog(ranks, perfect_zipf, 'g--', alpha=0.5,
                 label="Perfect Zipf (α=1.0)")

        ax.set_xlabel('Rank')
        ax.set_ylabel('Frequency')
        ax.set_title(f"Zipf's Law: {item_type.capitalize()}")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plot_path = self.config.output_dir / f'zipf_{item_type}.png'
        fig.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    def _empty_result(self):
        """Return empty result when no data."""
        return {
            'zipf_alpha': 0.0,
            'zipf_r_squared': 0.0,
            'top_10_coverage': 0.0,
            'top_100_coverage': 0.0,
            'entropy': 0.0,
            'unique_items': 0,
            'total_tokens': 0,
        }


class BrevityLawAnalyzer:
    """
    Brevity Law (Zipf's Law of Abbreviation)

    Law: Shorter items are used more frequently

    Correlation(length, log_frequency) should be negative and strong.
    For natural language: r ≈ -0.5 to -0.7
    """

    def __init__(self, config: LinguisticLawsConfig):
        self.config = config

    def analyze_length_frequency(
        self,
        items: List[str],
        item_type: str = "words"
    ) -> Dict[str, float]:
        """
        Analyze relationship between item length and frequency.

        Args:
            items: List of items (words, phrases, etc.)
            item_type: Type label

        Returns:
            Dict with metrics:
                - brevity_correlation: Correlation (should be negative)
                - mean_length: Average item length
                - length_weighted_freq: Are short items really more common?
        """
        # Count frequencies
        freq_counter = Counter(items)

        if len(freq_counter) == 0:
            return self._empty_result()

        # Build length-frequency pairs
        lengths = []
        log_frequencies = []

        for item, freq in freq_counter.items():
            if freq >= self.config.min_frequency:
                lengths.append(len(item))
                log_frequencies.append(np.log(freq))

        if len(lengths) == 0:
            return self._empty_result()

        lengths = np.array(lengths)
        log_frequencies = np.array(log_frequencies)

        # Pearson correlation
        correlation = np.corrcoef(lengths, log_frequencies)[0, 1]

        # Mean length (weighted by frequency)
        total_chars = sum(len(item) * freq for item, freq in freq_counter.items())
        total_tokens = sum(freq_counter.values())
        mean_length = total_chars / total_tokens if total_tokens > 0 else 0.0

        # Length distribution
        length_bins = defaultdict(int)
        for item, freq in freq_counter.items():
            length_bins[len(item)] += freq

        # Plot if requested
        if self.config.save_plots and self.config.output_dir:
            self._plot_brevity(lengths, log_frequencies, correlation, item_type)

        return {
            'brevity_correlation': float(correlation),
            'mean_length': float(mean_length),
            'length_variance': float(np.var(lengths)),
        }

    def _plot_brevity(self, lengths, log_frequencies, correlation, item_type):
        """Generate brevity law plot."""
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.scatter(lengths, log_frequencies, alpha=0.5)

        # Trend line
        z = np.polyfit(lengths, log_frequencies, 1)
        p = np.poly1d(z)
        x_line = np.linspace(lengths.min(), lengths.max(), 100)
        ax.plot(x_line, p(x_line), 'r-',
               label=f"Trend (r={correlation:.3f})")

        ax.set_xlabel('Length (characters)')
        ax.set_ylabel('Log Frequency')
        ax.set_title(f"Brevity Law: {item_type.capitalize()}")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plot_path = self.config.output_dir / f'brevity_{item_type}.png'
        fig.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    def _empty_result(self):
        return {
            'brevity_correlation': 0.0,
            'mean_length': 0.0,
            'length_variance': 0.0,
        }


class MenzerathLawAnalyzer:
    """
    Menzerath's Law (Law of Diminishing Returns)

    Law: Longer constructs are composed of shorter constituents

    Examples:
    - Longer words use shorter syllables
    - Longer sentences use shorter words
    - Longer phrases use shorter constituents

    Relationship: constituent_length ∝ construct_length^(-β)
    For natural language: β ≈ 0.3-0.5
    """

    def __init__(self, config: LinguisticLawsConfig):
        self.config = config

    def analyze_word_syllable_lengths(
        self,
        words: List[str],
        syllable_counts: Optional[Dict[str, int]] = None
    ) -> Dict[str, float]:
        """
        Analyze Menzerath's law for words and syllables.

        If syllable_counts not provided, estimates based on vowel clusters.

        Args:
            words: List of words
            syllable_counts: Optional dict mapping word → syllable count

        Returns:
            Dict with metrics:
                - menzerath_beta: Exponent (should be ~0.3-0.5)
                - r_squared: Fit quality
        """
        if syllable_counts is None:
            syllable_counts = self._estimate_syllables(words)

        # Build word_length → avg_syllable_length pairs
        word_lengths = defaultdict(list)  # word_length → list of avg syllable lengths

        for word in set(words):
            if word in syllable_counts:
                n_syllables = syllable_counts[word]
                if n_syllables > 0:
                    avg_syllable_len = len(word) / n_syllables
                    word_lengths[len(word)].append(avg_syllable_len)

        if len(word_lengths) < 3:  # Need at least 3 points
            return self._empty_result()

        # Average syllable length for each word length
        construct_lengths = []
        constituent_lengths = []

        for word_len, syllable_lens in word_lengths.items():
            if len(syllable_lens) >= 3:  # Need enough samples
                construct_lengths.append(word_len)
                constituent_lengths.append(np.mean(syllable_lens))

        if len(construct_lengths) < 3:
            return self._empty_result()

        construct_lengths = np.array(construct_lengths)
        constituent_lengths = np.array(constituent_lengths)

        # Fit Menzerath's law: log(constituent) = -β * log(construct) + c
        log_construct = np.log(construct_lengths)
        log_constituent = np.log(constituent_lengths)

        A = np.vstack([log_construct, np.ones(len(log_construct))]).T
        beta, c = np.linalg.lstsq(A, log_constituent, rcond=None)[0]
        beta = -beta  # Positive convention

        # R-squared
        predicted = -beta * log_construct + c
        ss_res = np.sum((log_constituent - predicted) ** 2)
        ss_tot = np.sum((log_constituent - np.mean(log_constituent)) ** 2)
        r_squared = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0.0

        # Plot if requested
        if self.config.save_plots and self.config.output_dir:
            self._plot_menzerath(construct_lengths, constituent_lengths, beta, r_squared)

        return {
            'menzerath_beta': float(beta),
            'menzerath_r_squared': float(r_squared),
        }

    def _estimate_syllables(self, words: List[str]) -> Dict[str, int]:
        """
        Rough syllable count estimation based on vowel clusters.

        This is approximate! For production, use pyphen or syllables library.
        """
        syllable_counts = {}
        vowels = set('aeiouyAEIOUY')

        for word in set(words):
            count = 0
            prev_was_vowel = False

            for char in word:
                is_vowel = char in vowels
                if is_vowel and not prev_was_vowel:
                    count += 1
                prev_was_vowel = is_vowel

            # Every word has at least 1 syllable
            syllable_counts[word] = max(1, count)

        return syllable_counts

    def _plot_menzerath(self, construct_lengths, constituent_lengths, beta, r_squared):
        """Generate Menzerath's law plot."""
        fig, ax = plt.subplots(figsize=(10, 6))

        ax.loglog(construct_lengths, constituent_lengths, 'o', alpha=0.5, label='Observed')

        # Fitted line
        x_fit = np.linspace(construct_lengths.min(), construct_lengths.max(), 100)
        y_fit = construct_lengths[0] / constituent_lengths[0] * (x_fit / construct_lengths[0]) ** (-beta)
        ax.loglog(x_fit, y_fit, 'r-',
                 label=f"Menzerath (β={beta:.2f}, R²={r_squared:.3f})")

        ax.set_xlabel('Word Length (characters)')
        ax.set_ylabel('Average Syllable Length (characters)')
        ax.set_title("Menzerath's Law: Word vs. Syllable Length")
        ax.legend()
        ax.grid(True, alpha=0.3)

        plot_path = self.config.output_dir / 'menzerath_words.png'
        fig.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close(fig)

    def _empty_result(self):
        return {
            'menzerath_beta': 0.0,
            'menzerath_r_squared': 0.0,
        }


class LinguisticLawsAnalyzer:
    """
    Comprehensive linguistic analysis using Zipf, Brevity, and Menzerath laws.

    Usage:
        analyzer = LinguisticLawsAnalyzer(config)

        # Analyze generated text
        metrics = analyzer.analyze_text(generated_text)

        # Returns:
        {
            'zipf_alpha_words': 0.98,       # Close to 1.0 = natural
            'zipf_r_squared_words': 0.95,   # High fit = good structure
            'brevity_correlation': -0.62,   # Negative = shorter is more common
            'menzerath_beta': 0.41,         # ~0.3-0.5 = natural composition
            ...
        }
    """

    def __init__(self, config: LinguisticLawsConfig):
        self.config = config
        self.zipf = ZipfAnalyzer(config)
        self.brevity = BrevityLawAnalyzer(config)
        self.menzerath = MenzerathLawAnalyzer(config)

    def analyze_text(self, text: str) -> Dict[str, float]:
        """
        Comprehensive linguistic analysis of generated text.

        Args:
            text: Generated text to analyze

        Returns:
            Dict with all linguistic law metrics
        """
        # Tokenize (simple whitespace split for now)
        tokens = text.split()

        # Extract different levels
        words = [t.lower().strip('.,!?;:"()[]{}') for t in tokens]
        words = [w for w in words if len(w) > 0]

        bigrams = [words[i] + words[i+1] for i in range(len(words)-1)]

        characters = list(text)

        # Analyze each level
        metrics = {}

        # Zipf analysis
        zipf_words = self.zipf.analyze_distribution(words, "words")
        metrics.update({f'zipf_{k}_words': v for k, v in zipf_words.items()})

        zipf_bigrams = self.zipf.analyze_distribution(bigrams, "bigrams")
        metrics.update({f'zipf_{k}_bigrams': v for k, v in zipf_bigrams.items()})

        zipf_chars = self.zipf.analyze_distribution(characters, "characters")
        metrics.update({f'zipf_{k}_chars': v for k, v in zipf_chars.items()})

        # Brevity analysis
        brevity_words = self.brevity.analyze_length_frequency(words, "words")
        metrics.update({f'brevity_{k}_words': v for k, v in brevity_words.items()})

        # Menzerath analysis
        menzerath = self.menzerath.analyze_word_syllable_lengths(words)
        metrics.update({f'menzerath_{k}': v for k, v in menzerath.items()})

        return metrics

    def validate_naturalness(self, metrics: Dict[str, float]) -> Dict[str, bool]:
        """
        Check if metrics indicate natural language patterns.

        Args:
            metrics: Output from analyze_text()

        Returns:
            Dict of validation checks (True = natural, False = problematic)
        """
        checks = {}

        # Zipf's law (alpha should be close to 1.0)
        zipf_alpha = metrics.get('zipf_zipf_alpha_words', 0.0)
        checks['zipf_natural'] = 0.7 < zipf_alpha < 1.3
        checks['zipf_fit_good'] = metrics.get('zipf_zipf_r_squared_words', 0.0) > 0.8

        # Brevity law (correlation should be negative)
        brevity_corr = metrics.get('brevity_brevity_correlation_words', 0.0)
        checks['brevity_natural'] = brevity_corr < -0.3

        # Menzerath's law (beta should be ~0.3-0.5)
        menzerath_beta = metrics.get('menzerath_menzerath_beta', 0.0)
        checks['menzerath_natural'] = 0.2 < menzerath_beta < 0.7
        checks['menzerath_fit_good'] = metrics.get('menzerath_menzerath_r_squared', 0.0) > 0.6

        # Overall naturalness
        checks['overall_natural'] = all([
            checks.get('zipf_natural', False),
            checks.get('brevity_natural', False),
            checks.get('menzerath_natural', False),
        ])

        return checks
