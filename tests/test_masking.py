import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.masking import apply_spectral_mask, fault_band_mask

FREQS = np.fft.rfftfreq(2048, d=1 / 12000)  # 1025 bins, 0-6 kHz


def test_kept_bins_unchanged_and_rest_exactly_zero():
    magnitude = np.arange(1025, dtype=float) + 1.0
    masked = apply_spectral_mask(FREQS, magnitude, rpm=1797)
    keep = fault_band_mask(FREQS, 1797)
    assert len(masked) == 1025
    assert np.array_equal(masked[keep], magnitude[keep])
    assert np.all(masked[~keep] == 0.0)


def test_kept_bin_counts():
    assert fault_band_mask(FREQS, 1797).sum() == 49
    assert fault_band_mask(FREQS, 1730).sum() == 46


def test_fault_peak_preserved_and_off_band_peak_hidden():
    magnitude = np.zeros(1025)
    bpfo_bin = int(np.argmin(np.abs(FREQS - 107.37)))  # BPFO at 1797 rpm
    off_bin = int(np.argmin(np.abs(FREQS - 3000.0)))
    magnitude[bpfo_bin] = 5.0
    magnitude[off_bin] = 9.0
    masked = apply_spectral_mask(FREQS, magnitude, rpm=1797)
    assert masked[bpfo_bin] == 5.0
    assert masked[off_bin] == 0.0
    assert int(np.argmax(masked)) == bpfo_bin


def test_custom_keep_mask_same_bin_count_for_ablation():
    # Wrong-bands / random ablation rows must keep the same ~49 bins
    # elsewhere, so the masked percentage stays equal across rows.
    keep = np.zeros(1025, dtype=bool)
    keep[-49:] = True
    magnitude = np.ones(1025)
    masked = apply_spectral_mask(FREQS, magnitude, keep_mask=keep)
    assert np.count_nonzero(masked) == 49
    assert np.all(masked[-49:] == 1.0) and np.all(masked[:-49] == 0.0)


def test_input_not_modified():
    magnitude = np.ones(1025)
    apply_spectral_mask(FREQS, magnitude, rpm=1797)
    assert np.all(magnitude == 1.0)


def test_bad_inputs_raise():
    for call in (
        lambda: apply_spectral_mask(FREQS, [], rpm=1797),
        lambda: apply_spectral_mask(FREQS, [[1.0, 2.0]], rpm=1797),
        lambda: apply_spectral_mask(FREQS, np.ones(1025),
                                    keep_mask=np.ones(10, dtype=bool)),
        lambda: apply_spectral_mask(FREQS, np.ones(1025)),
    ):
        try:
            call()
            raise AssertionError("should have raised")
        except ValueError:
            pass
