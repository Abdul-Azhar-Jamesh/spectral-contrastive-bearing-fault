"""Spectral masking: keep fault bands, hide everything else.

Approved 31 Dec 2026: hard zero outside the fault bands, full-length
spectrum kept. Bins inside ``fault_bands(rpm)`` are unchanged and
every other bin is set to exactly 0, so a 2048-sample window still
gives a fixed-length 1025-bin spectrum for the encoder. At 1797 rpm
only about 49 of 1025 bins survive; that strong physics filter is
the point of the method, not a mild attenuation.

An optional ``keep_mask`` lets the second-half ablation reuse this
code unchanged: the random and wrong-bands rows must keep the same
number of bins as the fault bands (about 49) somewhere else and hide
the rest, so the masked percentage stays equal across rows.

Usage:
    freqs, magnitude = spectrum(window)          # src.spectrum
    masked = apply_spectral_mask(freqs, magnitude, rpm=1797)
"""

import numpy as np

from src.bearing import fault_bands


def fault_band_mask(freqs, rpm):
    """Return a boolean array, True where a bin lies in a fault band."""
    freqs = np.asarray(freqs, dtype=float)
    if freqs.ndim != 1 or len(freqs) == 0:
        raise ValueError(f"freqs must be non-empty 1-D, got shape {freqs.shape}")
    keep = np.zeros(len(freqs), dtype=bool)
    for low, high in fault_bands(rpm):
        keep |= (freqs >= low) & (freqs <= high)
    return keep


def apply_spectral_mask(freqs, magnitude, rpm=None, keep_mask=None):
    """Return magnitude with non-kept bins set to exactly 0.

    By default the kept bins are the fault bands for ``rpm``. Pass
    ``keep_mask`` (boolean, same length as ``magnitude``) instead to
    keep a different set of bins, as the random / wrong-bands
    ablation rows will. The input is not modified and the output
    has the same length as the input.
    """
    magnitude = np.asarray(magnitude, dtype=float)
    if magnitude.ndim != 1 or len(magnitude) == 0:
        raise ValueError(
            f"magnitude must be non-empty 1-D, got shape {magnitude.shape}")
    if keep_mask is None:
        if rpm is None:
            raise ValueError("pass rpm, or keep_mask for a custom kept set")
        keep_mask = fault_band_mask(freqs, rpm)
    keep_mask = np.asarray(keep_mask, dtype=bool)
    if keep_mask.shape != magnitude.shape:
        raise ValueError(
            f"keep_mask shape {keep_mask.shape} does not match "
            f"magnitude shape {magnitude.shape}")
    return np.where(keep_mask, magnitude, 0.0)
