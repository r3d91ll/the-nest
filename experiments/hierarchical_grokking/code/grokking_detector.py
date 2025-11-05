#!/usr/bin/env python3
"""
Grokking Detector - 5-Criteria Detection Logic

Monitors training metrics to identify grokking transitions based on:
1. Loss Drop: Sustained decrease >5% from plateau baseline
2. Convergence Jump: Improvement >2% beyond initial convergence
3. Loss Variance Reduction: 30% decrease in loss volatility
4. Layer Activation Shift: >15% change in active neuron distribution
5. Cycle-over-Cycle Improvement: 3+ consecutive cycles showing improvement

Automatic stopping when improvements plateau for 5 consecutive cycles.
"""

from dataclasses import dataclass
from typing import List, Dict, Optional
import numpy as np


@dataclass
class GrokkingState:
    """State tracking for grokking detection."""

    # Baseline metrics (from converged checkpoint)
    baseline_loss: float
    baseline_convergence: float
    baseline_layer_activations: Optional[Dict[int, float]] = None

    # Detection state
    grokking_detected: bool = False
    grokking_cycle: Optional[int] = None

    # Tracking windows
    recent_losses: List[float] = None
    recent_convergences: List[float] = None
    cycle_improvements: List[bool] = None

    # Cycle statistics
    cycles_without_improvement: int = 0

    def __post_init__(self):
        if self.recent_losses is None:
            self.recent_losses = []
        if self.recent_convergences is None:
            self.recent_convergences = []
        if self.cycle_improvements is None:
            self.cycle_improvements = []


class GrokkingDetector:
    """Detects grokking transitions using 5 criteria."""

    def __init__(
        self,
        baseline_loss: float,
        baseline_convergence: float,
        window_size: int = 100,
        variance_window: int = 500
    ):
        """
        Initialize detector with baseline metrics from converged checkpoint.

        Args:
            baseline_loss: Initial loss from checkpoint
            baseline_convergence: Initial convergence % from checkpoint
            window_size: Number of iterations for moving average (default: 100)
            variance_window: Window for loss variance calculation (default: 500)
        """
        self.state = GrokkingState(
            baseline_loss=baseline_loss,
            baseline_convergence=baseline_convergence
        )
        self.window_size = window_size
        self.variance_window = variance_window

        # Thresholds
        self.LOSS_DROP_THRESHOLD = 0.05  # 5% drop
        self.CONVERGENCE_JUMP_THRESHOLD = 2.0  # 2% improvement
        self.VARIANCE_REDUCTION_THRESHOLD = 0.30  # 30% reduction
        self.LAYER_SHIFT_THRESHOLD = 0.15  # 15% change
        self.CONSECUTIVE_IMPROVEMENTS = 3  # 3 consecutive cycles
        self.PLATEAU_CYCLES = 5  # Stop after 5 cycles without improvement

    def update(
        self,
        iteration: int,
        cycle: int,
        loss: float,
        convergence: float,
        layer_activations: Optional[Dict[int, float]] = None
    ) -> Dict[str, any]:
        """
        Update detector with new metrics and check for grokking.

        Args:
            iteration: Current iteration number
            cycle: Current cycle number
            loss: Current training loss
            convergence: Current convergence percentage
            layer_activations: Dict of {layer_num: active_neuron_count}

        Returns:
            Dict with detection results and indicators
        """
        # Update tracking windows
        self.state.recent_losses.append(loss)
        self.state.recent_convergences.append(convergence)

        # Trim windows to size
        if len(self.state.recent_losses) > self.variance_window:
            self.state.recent_losses = self.state.recent_losses[-self.variance_window:]
        if len(self.state.recent_convergences) > self.window_size:
            self.state.recent_convergences = self.state.recent_convergences[-self.window_size:]

        # Need minimum data before detection
        if len(self.state.recent_losses) < self.window_size:
            return self._no_detection_result(iteration, cycle)

        # Check all 5 criteria
        criteria = {
            '1_loss_drop': self._check_loss_drop(),
            '2_convergence_jump': self._check_convergence_jump(convergence),
            '3_variance_reduction': self._check_variance_reduction(),
            '4_layer_shift': self._check_layer_shift(layer_activations),
            '5_cycle_improvement': self._check_cycle_improvement(cycle, loss, convergence)
        }

        # Count active criteria (excluding None for unavailable data)
        active_criteria = [v for v in criteria.values() if v is not None]
        criteria_met = sum(active_criteria)

        # Grokking detected if 3+ criteria triggered
        if not self.state.grokking_detected and criteria_met >= 3:
            self.state.grokking_detected = True
            self.state.grokking_cycle = cycle

        # Calculate improvements
        loss_drop_pct = ((self.state.baseline_loss - loss) / self.state.baseline_loss) * 100
        convergence_improvement = convergence - self.state.baseline_convergence

        # Check for plateau (should we stop?)
        should_stop = self.state.cycles_without_improvement >= self.PLATEAU_CYCLES

        return {
            'grokking_detected': self.state.grokking_detected,
            'grokking_cycle': self.state.grokking_cycle,
            'criteria_met': criteria_met,
            'criteria': criteria,
            'loss_drop_pct': loss_drop_pct,
            'convergence_improvement': convergence_improvement,
            'cycles_without_improvement': self.state.cycles_without_improvement,
            'should_stop': should_stop
        }

    def _check_loss_drop(self) -> bool:
        """Criterion 1: Sustained loss decrease >5% from baseline."""
        if len(self.state.recent_losses) < self.window_size:
            return False

        recent_avg = np.mean(self.state.recent_losses[-self.window_size:])
        drop_pct = (self.state.baseline_loss - recent_avg) / self.state.baseline_loss

        return drop_pct > self.LOSS_DROP_THRESHOLD

    def _check_convergence_jump(self, current_convergence: float) -> bool:
        """Criterion 2: Convergence improvement >2% beyond baseline."""
        improvement = current_convergence - self.state.baseline_convergence
        return improvement > self.CONVERGENCE_JUMP_THRESHOLD

    def _check_variance_reduction(self) -> bool:
        """Criterion 3: Loss variance reduced by 30%."""
        if len(self.state.recent_losses) < self.variance_window:
            return False

        # Split window into early and recent halves
        mid_point = len(self.state.recent_losses) // 2
        early_losses = self.state.recent_losses[:mid_point]
        recent_losses = self.state.recent_losses[mid_point:]

        early_variance = np.var(early_losses)
        recent_variance = np.var(recent_losses)

        # Avoid division by zero
        if early_variance == 0:
            return False

        variance_reduction = (early_variance - recent_variance) / early_variance
        return variance_reduction > self.VARIANCE_REDUCTION_THRESHOLD

    def _check_layer_shift(self, layer_activations: Optional[Dict[int, float]]) -> Optional[bool]:
        """Criterion 4: Layer activation shift >15%."""
        if layer_activations is None:
            return None  # Data not available

        if self.state.baseline_layer_activations is None:
            # First measurement - set as baseline
            self.state.baseline_layer_activations = layer_activations.copy()
            return False

        # Calculate average shift across all layers
        shifts = []
        for layer_num in layer_activations:
            if layer_num not in self.state.baseline_layer_activations:
                continue

            baseline_active = self.state.baseline_layer_activations[layer_num]
            current_active = layer_activations[layer_num]

            # Avoid division by zero
            if baseline_active == 0:
                continue

            shift_pct = abs(current_active - baseline_active) / baseline_active
            shifts.append(shift_pct)

        if not shifts:
            return None

        avg_shift = np.mean(shifts)
        return avg_shift > self.LAYER_SHIFT_THRESHOLD

    def _check_cycle_improvement(
        self,
        current_cycle: int,
        current_loss: float,
        current_convergence: float
    ) -> bool:
        """Criterion 5: 3+ consecutive cycles showing improvement."""
        # Need at least one full cycle of data
        if len(self.state.recent_losses) < 10000:
            return False

        # Check if current metrics show improvement over baseline
        loss_improved = current_loss < self.state.baseline_loss
        convergence_improved = current_convergence > self.state.baseline_convergence
        cycle_improved = loss_improved or convergence_improved

        # Update improvement tracking
        if cycle_improved:
            self.state.cycles_without_improvement = 0
            self.state.cycle_improvements.append(True)
        else:
            self.state.cycles_without_improvement += 1
            self.state.cycle_improvements.append(False)

        # Keep only recent improvements
        if len(self.state.cycle_improvements) > 10:
            self.state.cycle_improvements = self.state.cycle_improvements[-10:]

        # Check for consecutive improvements
        if len(self.state.cycle_improvements) < self.CONSECUTIVE_IMPROVEMENTS:
            return False

        recent_improvements = self.state.cycle_improvements[-self.CONSECUTIVE_IMPROVEMENTS:]
        return all(recent_improvements)

    def _no_detection_result(self, iteration: int, cycle: int) -> Dict[str, any]:
        """Return default result when insufficient data for detection."""
        return {
            'grokking_detected': False,
            'grokking_cycle': None,
            'criteria_met': 0,
            'criteria': {
                '1_loss_drop': False,
                '2_convergence_jump': False,
                '3_variance_reduction': False,
                '4_layer_shift': None,
                '5_cycle_improvement': False
            },
            'loss_drop_pct': 0.0,
            'convergence_improvement': 0.0,
            'cycles_without_improvement': 0,
            'should_stop': False
        }

    def summary(self) -> str:
        """Generate human-readable summary of grokking detection."""
        if not self.state.grokking_detected:
            return "No grokking detected yet."

        return (
            f"🎉 GROKKING DETECTED at Cycle {self.state.grokking_cycle}!\n"
            f"   Baseline Loss: {self.state.baseline_loss:.4f}\n"
            f"   Baseline Convergence: {self.state.baseline_convergence:.1f}%\n"
            f"   Current Status: Improved significantly beyond initial plateau"
        )


if __name__ == "__main__":
    # Test the detector
    detector = GrokkingDetector(
        baseline_loss=0.0908,
        baseline_convergence=91.1
    )

    print("Grokking Detector - Test Mode")
    print("=" * 60)
    print(f"Baseline Loss: {detector.state.baseline_loss}")
    print(f"Baseline Convergence: {detector.state.baseline_convergence}%")
    print()

    # Simulate grokking after 5 cycles
    for cycle in range(10):
        for iter_in_cycle in range(1000):  # Shortened for testing
            iteration = cycle * 10000 + iter_in_cycle

            # Simulate gradual improvement after cycle 5
            if cycle < 5:
                loss = 0.09 + np.random.normal(0, 0.005)
                convergence = 91.1 + np.random.normal(0, 0.2)
            else:
                # Grokking: sudden improvement
                loss = 0.06 + np.random.normal(0, 0.002)
                convergence = 94.0 + np.random.normal(0, 0.1)

            result = detector.update(
                iteration=iteration,
                cycle=cycle,
                loss=loss,
                convergence=convergence
            )

        # Print cycle summary
        print(f"Cycle {cycle}: "
              f"Loss={loss:.4f}, "
              f"Conv={convergence:.1f}%, "
              f"Criteria={result['criteria_met']}/5, "
              f"Grokking={result['grokking_detected']}")

        if result['grokking_detected'] and detector.state.grokking_cycle == cycle:
            print(f"\n{detector.summary()}\n")

        if result['should_stop']:
            print(f"\n⏹ Stopping: {result['cycles_without_improvement']} cycles without improvement")
            break
