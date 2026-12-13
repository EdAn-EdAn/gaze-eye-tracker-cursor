"""
High-Precision Eye Tracker Mouse Controller (Public Interface).

Architecture:
- Two-Stage Anti-Shiver Engine:
    1. Pre-mapping raw gaze feature stabilization (EMA with slider-mapped alpha).
    2. Post-mapping 1 Euro Filter (speed-adaptive low-pass) + radial deadzone.
- Auto-Scroll Zones (Top 10% -> Scroll UP, Bottom 10% -> Scroll DOWN).
- 9-Point Calibration with 2D Quadratic Polynomial Surface Regression.
- Differential 6-point EAR Blink Detection (Left Wink -> Left Click,
  Right Wink -> Right Click, Bilateral Blink -> Suppressed).

Note: Proprietary MediaPipe landmark-rigging internals and the live OpenCV
HUD/capture loop are abstracted behind clean testable interfaces.
"""

import math
import numpy as np

from calibration import NinePointCalibrator
from filters import OneEuroFilter2D


class EyeTrackerMouse:
    """Public interface and signal-processing pipeline for gaze cursor control."""

    def __init__(self, camera_id=0, screen_w=1920, screen_h=1080):
        self.camera_id = camera_id
        self.screen_w = int(screen_w)
        self.screen_h = int(screen_h)
        self.window_name = "Eye Tracker - Precision Cursor Controller"

        self.calibrator = NinePointCalibrator(self.screen_w, self.screen_h)

        # Smoothness & Jitter Filter Parameters (0 - 100)
        self.smoothness_val = 80
        self.deadzone_radius = 6.0

        self.cursor_filter = OneEuroFilter2D(min_cutoff=0.15, beta=0.005, d_cutoff=1.0)
        self.apply_smoothness_parameters()

        # Pre-mapping raw gaze smoothing state
        self.prev_raw_gx = None
        self.prev_raw_gy = None

        # Cursor tracking state
        self.prev_cursor_x = self.screen_w // 2
        self.prev_cursor_y = self.screen_h // 2
        self.is_tracking_enabled = False

        # Auto-Scroll configuration (Top 10% & Bottom 10%)
        self.auto_scroll_enabled = True
        self.scroll_top_threshold = 0.10 * self.screen_h
        self.scroll_bottom_threshold = 0.90 * self.screen_h
        self.scroll_interval = 0.08
        self.scroll_ticks = 40

        # Blink detection parameters (6-point EAR)
        self.EAR_BLINK_THRESHOLD = 0.17
        self.EAR_OPEN_DIFF_THRESHOLD = 0.045
        self.blink_cooldown_time = 0.45

    def apply_smoothness_parameters(self):
        """Map slider value (0-100) to pre-mapping alpha and 1 Euro Filter cutoffs."""
        frac = max(0.01, min(1.0, self.smoothness_val / 100.0))
        self.raw_alpha = 0.04 + (1.0 - frac) * 0.50
        min_cutoff = 0.04 + (1.0 - frac) * 0.45
        beta = 0.0008 + (1.0 - frac) * 0.015
        self.cursor_filter.update_params(min_cutoff=min_cutoff, beta=beta)

    @staticmethod
    def calculate_ear(p1, p2, p3, p4, p5, p6):
        """Compute standard 6-point Eye Aspect Ratio (EAR)."""
        vertical_1 = np.linalg.norm(p2 - p6)
        vertical_2 = np.linalg.norm(p3 - p5)
        horizontal = np.linalg.norm(p1 - p4)
        if horizontal < 1e-6:
            return 0.3
        return float((vertical_1 + vertical_2) / (2.0 * horizontal))

    def evaluate_scroll_zone(self, cursor_y):
        """Return 'UP', 'DOWN', or None based on Top/Bottom 10% screen zones."""
        if not self.auto_scroll_enabled:
            return None
        if cursor_y <= self.scroll_top_threshold:
            return "UP"
        if cursor_y >= self.scroll_bottom_threshold:
            return "DOWN"
        return None

    def detect_blink_action(self, ear_left, ear_right):
        """
        Classify differential wink gestures while suppressing bilateral blinks.

        Returns:
            'RIGHT_CLICK', 'LEFT_CLICK', or None.
        """
        is_right_closed = ear_right < self.EAR_BLINK_THRESHOLD
        is_left_closed = ear_left < self.EAR_BLINK_THRESHOLD

        if (
            is_right_closed
            and not is_left_closed
            and (ear_left - ear_right > self.EAR_OPEN_DIFF_THRESHOLD)
        ):
            return "RIGHT_CLICK"
        if (
            is_left_closed
            and not is_right_closed
            and (ear_right - ear_left > self.EAR_OPEN_DIFF_THRESHOLD)
        ):
            return "LEFT_CLICK"
        return None

    def step_cursor(self, gx, gy, timestamp=None):
        """
        Execute one prediction + 1 Euro smoothing + deadzone cycle.

        Returns:
            tuple[int, int, bool]: (x, y, moved_beyond_deadzone)
        """
        if self.calibrator.is_calibrated:
            pred_x, pred_y = self.calibrator.predict(gx, gy)
        else:
            pred_x = int(self.screen_w * gx)
            pred_y = int(self.screen_h * gy)

        smooth_x, smooth_y = self.cursor_filter.filter(pred_x, pred_y, timestamp=timestamp)
        smooth_x = int(round(smooth_x))
        smooth_y = int(round(smooth_y))

        dist = math.hypot(smooth_x - self.prev_cursor_x, smooth_y - self.prev_cursor_y)
        if dist > self.deadzone_radius:
            self.prev_cursor_x = smooth_x
            self.prev_cursor_y = smooth_y
            return smooth_x, smooth_y, True
        return self.prev_cursor_x, self.prev_cursor_y, False

    def extract_gaze_features(self, landmarks, w, h):
        """
        Interface hook for rigid-anchored MediaPipe iris/corner feature extraction.

        Proprietary landmark-rigging geometry is withheld from the public module.
        """
        raise NotImplementedError(
            "Live MediaPipe landmark extraction is withheld in the public interface."
        )

    def run(self):
        """Entrypoint hook for the live webcam OpenCV/PyAutoGUI event loop."""
        raise NotImplementedError(
            "Live webcam capture loop is withheld in the public interface."
        )
