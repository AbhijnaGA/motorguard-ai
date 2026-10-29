"""Feature extraction utilities for calibrated three-axis acceleration windows.

Inputs are acceleration samples in g (convert from m/s² before calling). The
sampling rate and sensor mounting must be known and stable for comparisons.
"""
from __future__ import annotations
import numpy as np
from scipy.signal import detrend, find_peaks


def extract_vibration_features(x, y, z, sampling_rate_hz: float) -> dict:
    axes = [np.asarray(a, dtype=float).reshape(-1) for a in (x, y, z)]
    if sampling_rate_hz <= 0:
        raise ValueError("sampling_rate_hz must be positive")
    n = len(axes[0])
    if n < 8 or any(len(a) != n for a in axes):
        raise ValueError("x, y, z must have the same length with at least 8 samples")
    if not all(np.isfinite(a).all() for a in axes):
        raise ValueError("acceleration samples must be finite")
    # Remove per-axis DC/gravity bias for vibration amplitude features.
    centered = [detrend(a, type="constant") for a in axes]
    resultant = np.sqrt(sum(a*a for a in centered))
    rms = float(np.sqrt(np.mean(resultant**2)))
    peak = float(np.max(np.abs(resultant)))
    crest = float(peak / rms) if rms > 1e-12 else 0.0
    # Combine axis power spectra rather than FFT'ing the vector magnitude. The latter
    # can double the apparent frequency when a sinusoid changes sign.
    spectrum = sum(np.abs(np.fft.rfft(a))**2 for a in centered)
    frequencies = np.fft.rfftfreq(n, d=1.0/sampling_rate_hz)
    if len(spectrum) > 1:
        spectrum[0] = 0.0
        peak_idx = int(np.argmax(spectrum))
        dominant = float(frequencies[peak_idx])
    else:
        dominant = 0.0
    result = {
        "accel_x_rms": float(np.sqrt(np.mean(centered[0]**2))),
        "accel_y_rms": float(np.sqrt(np.mean(centered[1]**2))),
        "accel_z_rms": float(np.sqrt(np.mean(centered[2]**2))),
        "vibration_rms": rms,
        "peak_vibration": peak,
        "crest_factor": crest,
        "dominant_frequency_hz": dominant,
        "sampling_rate_hz": float(sampling_rate_hz),
        "window_samples": int(n),
        "window_seconds": float(n/sampling_rate_hz),
        "nyquist_frequency_hz": float(sampling_rate_hz/2.0),
        "frequency_resolution_hz": float(sampling_rate_hz/n),
    }
    return result
