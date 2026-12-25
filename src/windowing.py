"""Cut a 12 kHz signal into fixed-length windows.

Approved 24 Dec 2026: 2048-sample windows (about 0.17 s at 12 kHz),
50% overlap for pre-training, no overlap for evaluation. All windows
are kept; class imbalance is handled later with stratified batches
and class weights in pre-training, and by capping per class only in
the labelled few-shot sets. A short tail that cannot fill a window
is dropped, never padded.

Usage:
    windows = make_windows(signal)                     # pre-training
    windows = make_windows(signal, overlap=0.0)        # evaluation
    pairs = windows_with_metadata(signal, metadata)    # (window, meta)
"""

import numpy as np

WINDOW_SIZE = 2048
PRETRAIN_OVERLAP = 0.5
EVAL_OVERLAP = 0.0


def make_windows(signal, window_size=WINDOW_SIZE, overlap=PRETRAIN_OVERLAP):
    """Return windows as a 2-D array of shape (n_windows, window_size).

    Consecutive windows start ``window_size * (1 - overlap)`` samples
    apart, so overlap=0.5 steps by half a window and overlap=0.0
    gives back-to-back windows. A signal shorter than one window
    returns an empty array of shape (0, window_size).
    """
    signal = np.asarray(signal, dtype=float)
    if signal.ndim != 1:
        raise ValueError(f"signal must be 1-D, got shape {signal.shape}")
    if window_size <= 0:
        raise ValueError(f"window_size must be positive, got {window_size}")
    if not 0.0 <= overlap < 1.0:
        raise ValueError(f"overlap must be in [0, 1), got {overlap}")

    stride = max(1, round(window_size * (1.0 - overlap)))
    if len(signal) < window_size:
        return np.empty((0, window_size))
    starts = range(0, len(signal) - window_size + 1, stride)
    # Copy so callers can modify windows without touching the signal.
    return np.array([signal[s:s + window_size] for s in starts])


def windows_with_metadata(signal, metadata, window_size=WINDOW_SIZE,
                          overlap=PRETRAIN_OVERLAP):
    """Return [(window, metadata), ...] for one loaded file.

    Each metadata dict is a copy of the file metadata from
    src.data_loader, plus "start": the window's first sample index
    in the original signal. Keeping file/label/load on every window
    is what lets the split (by load) and the few-shot sampler work
    per window without losing track of which recording it came from.
    """
    stride = max(1, round(window_size * (1.0 - overlap)))
    windows = make_windows(signal, window_size, overlap)
    return [
        (window, {**metadata, "start": i * stride})
        for i, window in enumerate(windows)
    ]
