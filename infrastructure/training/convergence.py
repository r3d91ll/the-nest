"""
BDH Convergence Tracking

Reusable convergence detection and monitoring.
"""

from typing import Optional


class ConvergenceTracker:
    """
    Tracks training convergence using moving average of recent losses.

    Convergence is defined as:
        (initial_loss - current_avg_loss) / initial_loss >= threshold

    Features:
    - Moving average window (default: 100 iterations)
    - Configurable convergence threshold (default: 95%)
    - Delayed convergence checking (default: start at iteration 1000)
    """

    def __init__(self,
                 threshold: float = 0.95,
                 window_size: int = 100,
                 check_start_iteration: int = 1000):
        """
        Args:
            threshold: Convergence threshold (0.0 to 1.0, default: 0.95 = 95%)
            window_size: Number of recent losses for moving average (default: 100)
            check_start_iteration: Don't check convergence before this iteration (default: 1000)
        """
        self.threshold = threshold
        self.window_size = window_size
        self.check_start_iteration = check_start_iteration

        self.loss_window = []
        self.initial_loss: Optional[float] = None
        self.converged = False
        self.convergence_iteration: Optional[int] = None

    def update(self, loss: float, iteration: int) -> tuple[bool, float]:
        """
        Update convergence tracker with new loss value.

        Args:
            loss: Current training loss
            iteration: Current iteration number

        Returns:
            Tuple of (converged: bool, convergence_pct: float)
        """
        # Track initial loss (first update)
        if self.initial_loss is None:
            self.initial_loss = loss

        # Update moving average window
        self.loss_window.append(loss)
        if len(self.loss_window) > self.window_size:
            self.loss_window.pop(0)

        # Calculate convergence percentage
        convergence_pct = self._calculate_convergence_pct()

        # Check for convergence
        if (not self.converged and
            iteration >= self.check_start_iteration and
            convergence_pct >= (self.threshold * 100)):
            self.converged = True
            self.convergence_iteration = iteration

        return self.converged, convergence_pct

    def _calculate_convergence_pct(self) -> float:
        """Calculate current convergence percentage."""
        if self.initial_loss is None or len(self.loss_window) == 0:
            return 0.0

        avg_recent_loss = sum(self.loss_window) / len(self.loss_window)
        convergence_pct = ((self.initial_loss - avg_recent_loss) / self.initial_loss) * 100

        # Clamp to 0-100%
        return max(0.0, min(100.0, convergence_pct))

    def get_status(self) -> dict:
        """
        Get current convergence status.

        Returns:
            Dict with convergence metrics
        """
        return {
            'converged': self.converged,
            'convergence_pct': self._calculate_convergence_pct(),
            'convergence_iteration': self.convergence_iteration,
            'threshold': self.threshold * 100,  # Convert to percentage
            'window_size': len(self.loss_window),
            'initial_loss': self.initial_loss,
            'current_avg_loss': sum(self.loss_window) / len(self.loss_window) if self.loss_window else None
        }

    def reset(self):
        """Reset convergence tracker."""
        self.loss_window = []
        self.initial_loss = None
        self.converged = False
        self.convergence_iteration = None
