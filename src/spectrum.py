"""One-sided FFT spectrum of a 12 kHz window.

Approved 28 Dec 2026: mean removed, Hann window (less spectral
leakage, so fault peaks stay sharp for the fault-band work), one-sided
rFFT, magnitude scaled so a pure sine's peak reads back as its
amplitude. A 2048-sample window at 12 kHz gives 1025 bins, about
5.86 Hz apart, covering 0-6 kHz.

Usage:
    freqs, magnitude = spectrum(window)
    save_spectrum_plot(freqs, magnitude, "spectrum.png")
"""

import numpy as np

SAMPLE_RATE = 12000  # Hz, matches src.data_loader.SAMPLE_RATE


def spectrum(window, sample_rate=SAMPLE_RATE):
    """Return (freqs_hz, magnitude) for one 1-D window."""
    window = np.asarray(window, dtype=float)
    if window.ndim != 1 or len(window) == 0:
        raise ValueError(f"window must be non-empty 1-D, got shape {window.shape}")
    if sample_rate <= 0:
        raise ValueError(f"sample_rate must be positive, got {sample_rate}")
    hann = np.hanning(len(window))
    values = np.fft.rfft((window - window.mean()) * hann)
    magnitude = 2.0 * np.abs(values) / hann.sum()
    magnitude[0] /= 2.0  # DC is not doubled in a one-sided spectrum
    if len(window) % 2 == 0:
        magnitude[-1] /= 2.0  # neither is Nyquist
    return np.fft.rfftfreq(len(window), d=1.0 / sample_rate), magnitude


def save_spectrum_plot(freqs, magnitude, path, title="FFT spectrum"):
    """Save a magnitude-vs-frequency plot to path (PNG)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(freqs, magnitude, linewidth=0.8)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.set_title(title)
    ax.set_xlim(freqs[0], freqs[-1])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path
