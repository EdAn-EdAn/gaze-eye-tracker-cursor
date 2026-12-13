<p align="center">
  <img src="./hero_banner.svg" width="100%" alt="gaze-eye-tracker-cursor: two-stage anti-shiver webcam gaze cursor controller with 9-point quadratic calibration, 1 Euro filtering, and differential EAR wink clicks">
</p>

Hands-free webcam cursor controller built around a **two-stage anti-shiver pipeline**, **9-point 2D quadratic calibration**, **auto-scroll edge zones**, and **differential Eye Aspect Ratio (EAR) wink clicks**.

> **Public Showcase Interface:** This repository exposes the clean, testable signal-processing modules, calibration regressor, schema, and automated verification suite. Proprietary MediaPipe landmark-rigging geometry and the live OpenCV capture/HUD loop are abstracted behind interface hooks in [`eye_tracker.py`](./eye_tracker.py) and [`calibration.py`](./calibration.py).

---

## Explainer Video & Measured Signal Proof

<p align="center">
  <a href="./explainer_demo.mp4">
    <img src="./explainer_preview.gif" alt="Watch 4:3 Architecture Explainer (click for full MP4 with audio)" width="85%" />
  </a>
</p>

> *Click the preview above to open the full 4:3 (`1280×960`) Ligne-Claire explainer video ([`explainer_demo.mp4`](./explainer_demo.mp4)) with handpan audio.*

<p align="center">
  <img src="./latency_smoothing.svg" width="100%" alt="Observed 1 Euro Filter variance reduction from 5.827 to 0.088 (98.49% jitter cut) and saccade step response">
</p>

| Component | Observed Metric | Verification Source |
| :--- | :--- | :--- |
| **`OneEuroFilter2D`** | Variance reduced `5.827` → `0.088` (**98.49% jitter cut** at `30.3 Hz`, `σ = 3.0 px`) | [`test_eye_tracker.py`](./test_eye_tracker.py) |
| **`NinePointCalibrator`** | `0.00 px` mean / `0.00 px` max error on `1920x1080` `3x3` synthetic grid | [`benchmark_summary.json`](./benchmark_summary.json) |
| **Auto-Scroll Zones** | Top `10%` (`y <= 108 px`) & Bottom `10%` (`y >= 972 px`) at `1080p` | [`eye_tracker.py`](./eye_tracker.py) |
| **Differential EAR Clicks** | Wink threshold `EAR < 0.17`, inter-eye delta `> 0.045`, bilateral blinks suppressed | [`eye_tracker.py`](./eye_tracker.py) |

---

## Architecture

<p align="center">
  <img src="./architecture_diagram.svg" width="100%" alt="Five-stage pipeline: Webcam and FaceMesh, Pre-Mapping EMA, 9-Point Quadratic Fit, 1 Euro Filter plus Deadzone, and OS Cursor Actions">
</p>

1. **Pre-Mapping EMA Stabilization** — Damps raw normalized iris coordinates `(gx, gy)` using slider-mapped `raw_alpha` before non-linear projection.
2. **9-Point Quadratic Surface Fit** — Fits 6 bivariate terms `[1, gx, gy, gx^2, gy^2, gx*gy]` across a `3x3` grid (`15%..85%`) via SVD least-squares (`np.linalg.lstsq`).
3. **Post-Mapping `OneEuroFilter2D` + Deadzone** — Keeps `min_cutoff` low during fixation to eliminate tremor, ramps cutoff with speed coefficient `beta` during rapid saccades, and locks micro-jitter within a `6.0 px` radial deadzone.
4. **Hands-Free Gestures** — Top/bottom `10%` screen zones trigger smooth scrolling; asymmetric single-eye winks trigger Left/Right clicks while bilateral natural blinks are suppressed.

---

## Quick Start & Verification

Install dependencies from [`requirements.txt`](./requirements.txt) and run the automated test suite:

```powershell
pip install -r requirements.txt
python test_eye_tracker.py
```

---

## Repository Files

| File | Role |
| :--- | :--- |
| [`eye_tracker.py`](./eye_tracker.py) | `EyeTrackerMouse` public pipeline, smoothness mapping, EAR blink & scroll logic |
| [`calibration.py`](./calibration.py) | `NinePointCalibrator` 3x3 grid, 6-term SVD regression, and JSON persistence |
| [`filters.py`](./filters.py) | `LowPassFilter`, `OneEuroFilter1D`, and `OneEuroFilter2D` (CHI 2012) |
| [`test_eye_tracker.py`](./test_eye_tracker.py) | Automated unit tests for filtering, calibration, auto-scroll, and EAR logic |
| [`calibration_schema.json`](./calibration_schema.json) | Sanitized JSON Schema for persistent 9-point calibration profiles |
| [`benchmark_summary.json`](./benchmark_summary.json) | Machine-readable summary of observed test & threshold metrics |
| [`requirements.txt`](./requirements.txt) | Core Python dependencies (`opencv-python`, `mediapipe`, `numpy`, `PyAutoGUI`) |
| [`hero_banner.svg`](./hero_banner.svg) | Project-native SVG hero banner |
| [`architecture_diagram.svg`](./architecture_diagram.svg) | Five-stage signal pipeline diagram |
| [`latency_smoothing.svg`](./latency_smoothing.svg) | Observed jitter variance reduction & step-response chart |
| [`explainer_demo.mp4`](./explainer_demo.mp4) | 4:3 (`1280×960`) Ligne-Claire Ink Story architecture explainer video |
| [`LICENSE`](./LICENSE) | MIT License |
