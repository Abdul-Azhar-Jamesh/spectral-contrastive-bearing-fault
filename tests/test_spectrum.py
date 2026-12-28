import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.spectrum import save_spectrum_plot, spectrum


def test_sine_peak_lands_on_its_frequency_at_its_amplitude():
    t = np.arange(2048) / 12000
    tone = 171 * 12000 / 2048  # exactly on bin 171, so no leakage loss
    freqs, mag = spectrum(3.0 * np.sin(2 * np.pi * tone * t))
    assert len(freqs) == 1025 and freqs[-1] == 6000
    assert abs(freqs[1] - freqs[0] - 12000 / 2048) < 1e-9
    peak = int(np.argmax(mag))
    assert peak == 171 and abs(freqs[peak] - tone) < 1e-9
    assert abs(mag[peak] - 3.0) < 0.01


def test_dc_offset_does_not_dominate():
    t = np.arange(2048) / 12000
    _, mag = spectrum(5.0 + np.sin(2 * np.pi * 500 * t))
    assert mag[0] < 0.01


def test_bad_inputs_raise():
    for bad in ([], [[1.0, 2.0]]):
        try:
            spectrum(bad)
            raise AssertionError("should have raised")
        except ValueError:
            pass


def test_plot_is_saved(tmp_path):
    freqs, mag = spectrum(np.sin(2 * np.pi * 250 * np.arange(2048) / 12000))
    out = save_spectrum_plot(freqs, mag, tmp_path / "spectrum.png")
    assert Path(out).stat().st_size > 0
