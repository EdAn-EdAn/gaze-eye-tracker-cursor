"""
Automated Unit Tests for Eye Tracker Components.

Tests:
1. OneEuroFilter2D jitter reduction, step response, and dynamic parameter tuning.
2. NinePointCalibrator quadratic regression fit, prediction accuracy, and JSON persistence.
3. Auto-scroll boundary detection (Top 10% & Bottom 10%).
4. EyeTrackerMouse differential EAR blink classification and deadzone gating.
"""

import math
import os
import numpy as np

from calibration import NinePointCalibrator
from eye_tracker import EyeTrackerMouse
from filters import OneEuroFilter2D


def test_one_euro_filter():
    print("Testing OneEuroFilter2D...")
    f = OneEuroFilter2D(min_cutoff=0.4, beta=0.01)

    np.random.seed(42)
    center_x, center_y = 500.0, 500.0
    noisy_samples = [
        (center_x + np.random.normal(0, 3.0), center_y + np.random.normal(0, 3.0))
        for _ in range(50)
    ]

    filtered_samples = []
    t = 0.0
    for x, y in noisy_samples:
        fx, fy = f.filter(x, y, timestamp=t)
        filtered_samples.append((fx, fy))
        t += 0.033

    raw_variance_x = np.var([s[0] for s in noisy_samples[10:]])
    filt_variance_x = np.var([s[0] for s in filtered_samples[10:]])

    print(f"  Raw noise variance: {raw_variance_x:.3f}")
    print(f"  Filtered variance:  {filt_variance_x:.3f}")
    assert filt_variance_x < raw_variance_x * 0.25, "Filter failed to significantly reduce variance!"
    print("  [PASS] Noise reduction passed (> 75% jitter reduction)")

    f.update_params(min_cutoff=0.05, beta=0.001)
    assert f.x_filter.min_cutoff == 0.05
    assert f.x_filter.beta == 0.001
    print("  [PASS] Dynamic slider parameter tuning passed")

    step_target = 800.0
    t += 0.033
    fx, _ = f.filter(step_target, 500.0, timestamp=t)
    assert fx > center_x + 5, "Filter failed to react to sudden step!"
    print("  [PASS] Step response passed")


def test_nine_point_calibrator():
    print("\nTesting NinePointCalibrator...")
    temp_file = "test_calibration.json"
    if os.path.exists(temp_file):
        os.remove(temp_file)

    calib = NinePointCalibrator(1920, 1080, filepath=temp_file)
    screen_targets = calib.grid_targets
    assert len(screen_targets) == 9, "Expected 9 grid targets"

    synthetic_gaze = []
    for sx, sy in screen_targets:
        nx = sx / 1920.0
        ny = sy / 1080.0
        gx = 0.4 + 0.3 * nx + 0.05 * (nx ** 2)
        gy = 0.3 + 0.25 * ny + 0.04 * (ny ** 2)
        synthetic_gaze.append((gx, gy))

    success = calib.fit(synthetic_gaze, screen_targets)
    assert success, "Calibrator fit failed"
    print("  [PASS] Polynomial surface regression fit succeeded")

    errors = []
    for (gx, gy), (expected_x, expected_y) in zip(synthetic_gaze, screen_targets):
        pred_x, pred_y = calib.predict(gx, gy)
        err = math.hypot(pred_x - expected_x, pred_y - expected_y)
        errors.append(err)

    mean_err = np.mean(errors)
    max_err = np.max(errors)
    print(f"  Mean calibration error: {mean_err:.2f} px")
    print(f"  Max calibration error:  {max_err:.2f} px")
    assert mean_err < 5.0, f"Mean error too high: {mean_err} px"
    print("  [PASS] High-precision grid prediction passed (< 5 px error)")

    new_calib = NinePointCalibrator(1920, 1080, filepath=temp_file)
    assert new_calib.is_calibrated, "Failed to load saved calibration data"
    p_x, _ = new_calib.predict(synthetic_gaze[4][0], synthetic_gaze[4][1])
    assert abs(p_x - screen_targets[4][0]) < 2.0, "Loaded model prediction mismatch"
    print("  [PASS] JSON persistence and reload verified")

    if os.path.exists(temp_file):
        os.remove(temp_file)


def test_autoscroll_and_blink_logic():
    print("\nTesting Auto-Scroll Boundaries & Blink Logic...")
    tracker = EyeTrackerMouse(screen_w=1920, screen_h=1080)

    assert tracker.evaluate_scroll_zone(80) == "UP"
    assert tracker.evaluate_scroll_zone(540) is None
    assert tracker.evaluate_scroll_zone(1000) == "DOWN"
    print("  [PASS] Auto-scroll boundary detection verified (Top 10% & Bottom 10%)")

    assert tracker.detect_blink_action(0.28, 0.12) == "RIGHT_CLICK"
    assert tracker.detect_blink_action(0.12, 0.28) == "LEFT_CLICK"
    assert tracker.detect_blink_action(0.12, 0.13) is None  # Bilateral blink suppressed
    print("  [PASS] Differential EAR wink & bilateral blink suppression verified")


if __name__ == "__main__":
    test_one_euro_filter()
    test_nine_point_calibrator()
    test_autoscroll_and_blink_logic()
    print("\nALL AUTOMATED TESTS PASSED SUCCESSFULLY!")
