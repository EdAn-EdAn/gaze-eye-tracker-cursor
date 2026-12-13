"""
1 Euro Filter Implementation with Dynamic Parameter Tuning.

Reference:
    "1 € Filter: A Simple Speed-based Low-pass Filter for Noisy Input in HCI"
    Géry Casiez, Nicolas Roussel, Daniel Vogel (CHI 2012)
"""

import math
import time


class LowPassFilter:
    """First-order exponential moving average low-pass filter."""

    def __init__(self, alpha=0.5):
        self.alpha = alpha
        self.s = None

    def filter(self, value, alpha=None):
        """Apply exponential smoothing to a scalar sample."""
        if alpha is not None:
            self.alpha = alpha
        if self.s is None:
            self.s = value
        else:
            self.s = self.alpha * value + (1.0 - self.alpha) * self.s
        return self.s

    def reset(self):
        """Reset internal filter state."""
        self.s = None


class OneEuroFilter1D:
    """Speed-adaptive 1D low-pass filter for noisy real-time input."""

    def __init__(self, min_cutoff=0.4, beta=0.007, d_cutoff=1.0):
        """
        Initialize 1D 1 Euro Filter.

        Args:
            min_cutoff: Minimum cutoff frequency in Hz (lower = less stationary jitter).
            beta: Speed coefficient (higher = less lag during fast saccades).
            d_cutoff: Cutoff frequency in Hz for derivative estimation.
        """
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)

        self.x_filter = LowPassFilter()
        self.dx_filter = LowPassFilter()
        self.last_time = None

    def update_params(self, min_cutoff=None, beta=None, d_cutoff=None):
        """Dynamically update filter parameters (e.g. from UI smoothness slider)."""
        if min_cutoff is not None:
            self.min_cutoff = float(min_cutoff)
        if beta is not None:
            self.beta = float(beta)
        if d_cutoff is not None:
            self.d_cutoff = float(d_cutoff)

    @staticmethod
    def _compute_alpha(rate, cutoff):
        tau = 1.0 / (2.0 * math.pi * cutoff)
        te = 1.0 / rate
        return 1.0 / (1.0 + tau / te)

    def filter(self, x, timestamp=None):
        """Filter a 1D sample at the given timestamp (seconds)."""
        if timestamp is None:
            timestamp = time.time()

        if self.last_time is None:
            self.last_time = timestamp
            return self.x_filter.filter(x, 1.0)

        dt = timestamp - self.last_time
        self.last_time = timestamp

        if dt <= 1e-5:
            dt = 1e-4

        rate = 1.0 / dt

        prev_x = self.x_filter.s if self.x_filter.s is not None else x
        dx = (x - prev_x) * rate
        d_alpha = self._compute_alpha(rate, self.d_cutoff)
        edx = self.dx_filter.filter(dx, d_alpha)

        cutoff = self.min_cutoff + self.beta * abs(edx)
        alpha = self._compute_alpha(rate, cutoff)

        return self.x_filter.filter(x, alpha)

    def reset(self):
        """Reset filter state and timestamp history."""
        self.x_filter.reset()
        self.dx_filter.reset()
        self.last_time = None


class OneEuroFilter2D:
    """Convenience 2D wrapper pairing independent X and Y OneEuroFilter1D instances."""

    def __init__(self, min_cutoff=0.4, beta=0.007, d_cutoff=1.0):
        self.x_filter = OneEuroFilter1D(min_cutoff, beta, d_cutoff)
        self.y_filter = OneEuroFilter1D(min_cutoff, beta, d_cutoff)

    def update_params(self, min_cutoff=None, beta=None, d_cutoff=None):
        """Update cutoff and speed parameters for both axes."""
        self.x_filter.update_params(min_cutoff, beta, d_cutoff)
        self.y_filter.update_params(min_cutoff, beta, d_cutoff)

    def filter(self, x, y, timestamp=None):
        """Filter a 2D coordinate pair (x, y) at the given timestamp."""
        if timestamp is None:
            timestamp = time.time()
        filtered_x = self.x_filter.filter(x, timestamp)
        filtered_y = self.y_filter.filter(y, timestamp)
        return filtered_x, filtered_y

    def reset(self):
        """Reset both axis filters."""
        self.x_filter.reset()
        self.y_filter.reset()
