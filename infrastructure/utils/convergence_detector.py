#!/usr/bin/env python3
"""
BDH Convergence Detector with Quality Gates

Prevents v3 failure mode: model "converged" with 86% accuracy but produced word salad.

Convergence requires BOTH:
1. Traditional metrics (loss stability, Hebbian saturation)
2. Quality gates (coherent completions, accurate Q&A)
"""

import json
import torch
import numpy as np
from pathlib import Path
from collections import deque
from typing import Dict, Tuple, List, Optional


class ConvergenceDetector:
    """
    Detect convergence with quality gates.

    Traditional metrics (necessary but NOT sufficient):
    - Loss stability
    - Hebbian saturation
    - Minimum iterations

    Quality gates (the REAL test):
    - Completion coherence (can complete sentences)
    - Q&A accuracy (can answer questions)
    """

    def __init__(
        self,
        # Traditional thresholds
        convergence_window: int = 5000,
        convergence_threshold: float = 0.2,
        hebbian_growth_threshold: float = 0.02,
        min_iterations: int = 20000,
        # Quality gate thresholds
        completion_coherence_threshold: float = 0.7,  # 7/10 must be coherent
        qa_accuracy_threshold: float = 0.6,  # 60% accuracy
        # Grokking detection
        grokking_window: int = 1000,
        grokking_threshold: float = 10.0,
        # Test set
        test_set_path: Optional[Path] = None
    ):
        # Traditional metrics
        self.convergence_window = convergence_window
        self.convergence_threshold = convergence_threshold
        self.hebbian_growth_threshold = hebbian_growth_threshold
        self.min_iterations = min_iterations

        # Quality gate thresholds
        self.completion_coherence_threshold = completion_coherence_threshold
        self.qa_accuracy_threshold = qa_accuracy_threshold

        # Grokking
        self.grokking_window = grokking_window
        self.grokking_threshold = grokking_threshold

        # History tracking
        self.loss_history = deque(maxlen=convergence_window)
        self.acc_history = deque(maxlen=grokking_window)
        self.encoder_norm_history = deque(maxlen=convergence_window)
        self.decoder_norm_history = deque(maxlen=convergence_window)
        self.iteration_count = 0

        # Load test set
        self.test_set = None
        if test_set_path and test_set_path.exists():
            with open(test_set_path) as f:
                self.test_set = json.load(f)
            print(f"✓ Loaded test set: {len(self.test_set['completion_tests'])} completion, "
                  f"{len(self.test_set['qa_tests'])} Q&A tests")
        else:
            print(f"⚠ No test set loaded - quality gates disabled")

        # Quality history (for tracking trends)
        self.completion_coherence_history = []
        self.qa_accuracy_history = []

    def update(
        self,
        loss: float,
        accuracy: float,
        encoder_norm: Optional[float] = None,
        decoder_norm: Optional[float] = None
    ):
        """Update history with latest metrics."""
        self.loss_history.append(loss)
        self.acc_history.append(accuracy)

        if encoder_norm is not None:
            self.encoder_norm_history.append(encoder_norm)
        if decoder_norm is not None:
            self.decoder_norm_history.append(decoder_norm)

        self.iteration_count += 1

    def check_convergence(
        self,
        model: torch.nn.Module,
        device: str = 'cuda'
    ) -> Tuple[bool, Dict]:
        """
        Check if model has converged with quality.

        Returns:
            (converged, info_dict)
        """
        # Stage 1: Traditional metrics (necessary but not sufficient)
        trad_converged, trad_info = self._check_traditional_convergence()

        if not trad_converged:
            return False, {
                'stage': 'traditional',
                'reason': trad_info.get('reason', 'Traditional metrics not met'),
                **trad_info
            }

        # Stage 2: Quality gates (the REAL test - prevents v3 failure)
        if self.test_set is None:
            # No test set - fall back to traditional only (with warning)
            return True, {
                'stage': 'traditional_only',
                'warning': 'No quality gates (test set not loaded)',
                **trad_info
            }

        quality_passed, quality_info = self._check_quality_gates(model, device)

        if not quality_passed:
            return False, {
                'stage': 'quality',
                'reason': quality_info.get('reason', 'Quality gates failed'),
                **trad_info,
                **quality_info
            }

        # BOTH traditional AND quality passed!
        return True, {
            'stage': 'fully_converged',
            'message': 'Converged with quality (v3 failure mode avoided!)',
            **trad_info,
            **quality_info
        }

    def _check_traditional_convergence(self) -> Tuple[bool, Dict]:
        """Check traditional convergence metrics."""
        # Minimum iterations
        if self.iteration_count < self.min_iterations:
            return False, {
                'reason': f'Min iterations not met ({self.iteration_count}/{self.min_iterations})'
            }

        # Loss history
        if len(self.loss_history) < self.convergence_window:
            return False, {
                'reason': f'Insufficient loss history ({len(self.loss_history)}/{self.convergence_window})'
            }

        # Check loss stability
        losses = list(self.loss_history)
        loss_range = max(losses) - min(losses)
        loss_mean = np.mean(losses)
        loss_stable = loss_range < self.convergence_threshold

        # Check Hebbian norm saturation
        hebbian_saturated = False
        encoder_growth = 0.0
        decoder_growth = 0.0

        if len(self.encoder_norm_history) >= self.convergence_window:
            encoder_norms = list(self.encoder_norm_history)
            encoder_start = np.mean(encoder_norms[:100])
            encoder_end = np.mean(encoder_norms[-100:])
            encoder_growth = (encoder_end - encoder_start) / encoder_start if encoder_start > 0 else 0

            decoder_norms = list(self.decoder_norm_history)
            decoder_start = np.mean(decoder_norms[:100])
            decoder_end = np.mean(decoder_norms[-100:])
            decoder_growth = (decoder_end - decoder_start) / decoder_start if decoder_start > 0 else 0

            hebbian_saturated = (
                abs(encoder_growth) < self.hebbian_growth_threshold and
                abs(decoder_growth) < self.hebbian_growth_threshold
            )

        # BDH convergence requires BOTH
        converged = loss_stable and hebbian_saturated

        return converged, {
            'loss_range': loss_range,
            'loss_mean': loss_mean,
            'loss_stable': loss_stable,
            'encoder_growth': encoder_growth,
            'decoder_growth': decoder_growth,
            'hebbian_saturated': hebbian_saturated,
            'iterations': self.iteration_count
        }

    def _check_quality_gates(
        self,
        model: torch.nn.Module,
        device: str
    ) -> Tuple[bool, Dict]:
        """
        Check quality gates - prevents v3 word salad failure.

        Tests:
        1. Completion coherence (can complete sentences)
        2. Q&A accuracy (can answer questions)
        """
        model.eval()

        # Gate A: Completion coherence
        completion_score = self._test_completion_coherence(model, device)
        completion_passed = completion_score >= self.completion_coherence_threshold

        # Gate B: Q&A accuracy
        qa_score = self._test_qa_accuracy(model, device)
        qa_passed = qa_score >= self.qa_accuracy_threshold

        # Track history
        self.completion_coherence_history.append(completion_score)
        self.qa_accuracy_history.append(qa_score)

        # Both gates must pass
        both_passed = completion_passed and qa_passed

        model.train()

        if not both_passed:
            if not completion_passed:
                reason = f"Completion coherence too low ({completion_score:.1%} < {self.completion_coherence_threshold:.1%}) - v3 failure mode!"
            else:
                reason = f"Q&A accuracy too low ({qa_score:.1%} < {self.qa_accuracy_threshold:.1%})"
        else:
            reason = "Quality gates passed!"

        return both_passed, {
            'completion_score': completion_score,
            'completion_passed': completion_passed,
            'qa_score': qa_score,
            'qa_passed': qa_passed,
            'reason': reason
        }

    def _test_completion_coherence(
        self,
        model: torch.nn.Module,
        device: str
    ) -> float:
        """
        Test if model can complete passages coherently.

        Returns fraction of coherent completions (0.0 to 1.0).
        """
        completion_tests = self.test_set['completion_tests']

        # Sample 10 tests (don't test all every time - too slow)
        import random
        sample_tests = random.sample(completion_tests, min(10, len(completion_tests)))

        coherent_count = 0

        for test in sample_tests:
            prompt = test['prompt']
            target = test['target']

            # Generate completion
            generated = self._generate_text(model, prompt, max_tokens=50, device=device)

            # Check coherence
            if self._is_coherent(generated, target):
                coherent_count += 1

        return coherent_count / len(sample_tests)

    def _test_qa_accuracy(
        self,
        model: torch.nn.Module,
        device: str
    ) -> float:
        """
        Test if model can answer questions accurately.

        Returns fraction of correct answers (0.0 to 1.0).
        """
        qa_tests = self.test_set['qa_tests']

        # Sample 20 tests
        import random
        sample_tests = random.sample(qa_tests, min(20, len(qa_tests)))

        correct_count = 0

        for test in sample_tests:
            passage = test['passage']
            question = test['question']
            ground_truth = test['answer']

            # Format prompt
            prompt = f"Context: {passage}\n\nQuestion: {question}\n\nAnswer:"

            # Generate answer
            generated = self._generate_text(model, prompt, max_tokens=100, device=device)

            # Check accuracy (semantic similarity)
            if self._answers_match(generated, ground_truth):
                correct_count += 1

        return correct_count / len(sample_tests)

    def _generate_text(
        self,
        model: torch.nn.Module,
        prompt: str,
        max_tokens: int,
        device: str
    ) -> str:
        """Generate text from model (byte-level)."""
        # Convert prompt to bytes
        prompt_bytes = [ord(c) % 256 for c in prompt]
        context = torch.tensor(prompt_bytes, dtype=torch.long, device=device).unsqueeze(0)

        # Generate
        generated_bytes = []
        with torch.no_grad():
            for _ in range(max_tokens):
                # Forward pass
                logits = model(context)

                # Sample next token
                probs = torch.softmax(logits[0, -1, :], dim=-1)
                next_token = torch.multinomial(probs, num_samples=1).item()

                generated_bytes.append(next_token)

                # Append to context
                context = torch.cat([
                    context,
                    torch.tensor([[next_token]], dtype=torch.long, device=device)
                ], dim=1)

                # Stop on common terminators
                if next_token in [ord('.'), ord('\n'), ord('\n')]:
                    if len(generated_bytes) > 10:  # At least some content
                        break

        # Convert back to text
        try:
            generated_text = ''.join(chr(b) for b in generated_bytes)
        except:
            generated_text = ""  # Invalid bytes

        return generated_text

    def _is_coherent(self, generated: str, target: str) -> bool:
        """
        Check if generated text is coherent.

        Simple heuristics (prevents v3 word salad):
        - No excessive repetition
        - Forms words (not random characters)
        - Some overlap with target (on right track)
        """
        if len(generated.strip()) < 10:
            return False  # Too short

        # Check for repetition (word salad indicator)
        words = generated.split()
        if len(words) > 0:
            word_counts = {}
            for word in words:
                word_counts[word] = word_counts.get(word, 0) + 1
            max_repetition = max(word_counts.values())
            if max_repetition > 5:  # Same word 5+ times = word salad
                return False

        # Check for actual words (not character soup)
        avg_word_length = sum(len(w) for w in words) / len(words) if words else 0
        if avg_word_length < 2 or avg_word_length > 15:
            return False  # Too short (random chars) or too long (garbage)

        # Check overlap with target (some correct direction)
        target_words = set(target.lower().split())
        gen_words = set(generated.lower().split())
        overlap = len(target_words & gen_words) / len(target_words) if target_words else 0

        return overlap > 0.1  # At least 10% word overlap

    def _answers_match(self, generated: str, ground_truth: str) -> bool:
        """
        Check if generated answer matches ground truth.

        Uses word overlap (simple but effective).
        """
        if len(generated.strip()) < 5:
            return False

        # Normalize
        gen_words = set(generated.lower().split())
        truth_words = set(ground_truth.lower().split())

        # Remove stopwords
        stopwords = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by'}
        gen_words -= stopwords
        truth_words -= stopwords

        if not truth_words:
            return False

        # Check overlap
        overlap = len(gen_words & truth_words) / len(truth_words)

        return overlap > 0.4  # 40% keyword overlap = correct answer

    def check_grokking(self) -> Tuple[bool, Dict]:
        """Check if grokking occurred (sudden accuracy jump)."""
        if len(self.acc_history) < self.grokking_window:
            return False, {}

        accs = list(self.acc_history)
        acc_start = np.mean(accs[:100])
        acc_end = np.mean(accs[-100:])
        acc_jump = acc_end - acc_start

        grokked = acc_jump > self.grokking_threshold

        return grokked, {
            'acc_jump': acc_jump,
            'acc_start': acc_start,
            'acc_end': acc_end,
            'threshold': self.grokking_threshold
        }


if __name__ == '__main__':
    # Test the detector
    print("ConvergenceDetector with Quality Gates")
    print("=" * 80)
    print()
    print("Prevents v3 failure mode:")
    print("  v3: 86% character accuracy BUT word salad output")
    print("  v5: Must pass BOTH traditional metrics AND quality gates")
    print()
    print("Traditional metrics:")
    print("  • Loss stability (< 0.2 volatility)")
    print("  • Hebbian saturation (< 2% growth)")
    print("  • Min 20,000 iterations")
    print()
    print("Quality gates (the REAL test):")
    print("  • Completion coherence (70% coherent)")
    print("  • Q&A accuracy (60% correct)")
    print()
    print("This ensures v5 actually produces useful output!")
