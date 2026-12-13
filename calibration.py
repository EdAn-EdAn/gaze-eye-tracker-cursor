"""
9-Point Gaze Calibration Interface & Polynomial Surface Mapper.

Provides the 3x3 calibration target grid, 2D bivariate quadratic polynomial
regression via SVD least-squares, and JSON profile persistence conforming to
`calibration_schema.json`.
"""

import json
import os
import time
import numpy as np


class NinePointCalibrator:
    """9-point screen calibration and 2D quadratic gaze-to-screen mapper."""

    def __init__(self, screen_w, screen_h, filepath="calibration_data.json"):
        self.screen_w = int(screen_w)
        self.screen_h = int(screen_h)
        self.filepath = filepath

        # 3x3 grid covering 15% to 85% of screen dimensions
        xs = [0.15, 0.50, 0.85]
        ys = [0.15, 0.50, 0.85]
        self.grid_targets = [
            (int(x * self.screen_w), int(y * self.screen_h))
            for y in ys
            for x in xs
        ]

        # 6-term bivariate quadratic weights: [1, gx, gy, gx^2, gy^2, gx*gy]
        self.weights_x = None
        self.weights_y = None
        self.is_calibrated = False

        self.load_calibration()

    @staticmethod
    def _create_feature_vector(gx, gy):
        """Expand normalized gaze coordinates (gx, gy) into 6 quadratic terms."""
        return np.array([1.0, gx, gy, gx ** 2, gy ** 2, gx * gy], dtype=np.float64)

    def fit(self, gaze_points, screen_points):
        """
        Fit 2D quadratic polynomial using numerically stable SVD least-squares.

        Args:
            gaze_points: Sequence of (gx, gy) normalized gaze coordinates.
            screen_points: Sequence of (sx, sy) target screen coordinates.

        Returns:
            bool: True if regression succeeded and profile was saved.
        """
        if len(gaze_points) < 6:
            return False

        design = np.array(
            [self._create_feature_vector(gx, gy) for gx, gy in gaze_points],
            dtype=np.float64,
        )
        bx = np.array([pt[0] for pt in screen_points], dtype=np.float64)
        by = np.array([pt[1] for pt in screen_points], dtype=np.float64)

        self.weights_x, _, _, _ = np.linalg.lstsq(design, bx, rcond=None)
        self.weights_y, _, _, _ = np.linalg.lstsq(design, by, rcond=None)

        self.is_calibrated = True
        self.save_calibration(gaze_points, screen_points)
        return True

    def predict(self, gx, gy):
        """Map normalized gaze coordinates (gx, gy) to clamped screen pixels (sx, sy)."""
        if not self.is_calibrated or self.weights_x is None:
            return int(self.screen_w // 2), int(self.screen_h // 2)

        feat = self._create_feature_vector(gx, gy)
        sx = float(np.dot(feat, self.weights_x))
        sy = float(np.dot(feat, self.weights_y))

        sx = max(0, min(self.screen_w - 1, int(round(sx))))
        sy = max(0, min(self.screen_h - 1, int(round(sy))))
        return sx, sy

    def save_calibration(self, gaze_points=None, screen_points=None):
        """Persist polynomial weights and optional calibration pairs to JSON."""
        data = {
            "screen_w": self.screen_w,
            "screen_h": self.screen_h,
            "weights_x": self.weights_x.tolist() if self.weights_x is not None else [],
            "weights_y": self.weights_y.tolist() if self.weights_y is not None else [],
            "timestamp": time.time(),
        }
        if gaze_points and screen_points:
            data["calibration_pairs"] = [
                {
                    "gaze": [float(gp[0]), float(gp[1])],
                    "screen": [int(sp[0]), int(sp[1])],
                }
                for gp, sp in zip(gaze_points, screen_points)
            ]
        with open(self.filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def load_calibration(self):
        """Load polynomial weights from JSON if screen resolution matches."""
        if not os.path.exists(self.filepath):
            return False
        try:
            with open(self.filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
            if (
                data.get("screen_w") == self.screen_w
                and data.get("screen_h") == self.screen_h
            ):
                self.weights_x = np.array(data["weights_x"], dtype=np.float64)
                self.weights_y = np.array(data["weights_y"], dtype=np.float64)
                self.is_calibrated = True
                return True
        except Exception:
            return False
        return False

    def run_interactive_calibration(self, cap, face_mesh_extractor, extract_gaze_fn):
        """
        Interface hook for fullscreen 9-point interactive calibration.

        Proprietary saccade-settling, pulsing target UI, and outlier-rejection
        heuristics are intentionally withheld from the public showcase interface.
        """
        raise NotImplementedError(
            "Interactive fullscreen calibration UI is withheld in the public interface; "
            "provide gaze/screen pairs directly to `fit()`."
        )
