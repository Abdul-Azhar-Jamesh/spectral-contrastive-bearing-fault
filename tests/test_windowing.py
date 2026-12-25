import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.windowing import make_windows, windows_with_metadata


def test_pretraining_overlap_steps_by_half_window():
    windows = make_windows(np.arange(6144.0))  # 2048 window, 50% overlap
    assert windows.shape == (5, 2048)
    assert windows[1][0] == 1024  # second window starts half a window in


def test_evaluation_windows_do_not_overlap():
    windows = make_windows(np.arange(6144.0), overlap=0.0)
    assert windows.shape == (3, 2048)
    assert windows[1][0] == 2048


def test_short_tail_is_dropped_not_padded():
    windows = make_windows(np.arange(3000.0), overlap=0.0)
    assert windows.shape == (1, 2048)
    assert make_windows(np.arange(100.0)).shape == (0, 2048)


def test_bad_inputs_raise():
    for kwargs in ({"window_size": 0}, {"overlap": 1.0}, {"overlap": -0.5}):
        try:
            make_windows(np.arange(4096.0), **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")
    try:
        make_windows(np.zeros((2, 4096)))
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for 2-D signal")


def test_metadata_is_copied_with_start_index():
    meta = {"file": 105, "label": "inner_race", "load": 0}
    pairs = windows_with_metadata(np.arange(4096.0), meta, overlap=0.0)
    assert [m["start"] for _, m in pairs] == [0, 2048]
    assert all(m["label"] == "inner_race" for _, m in pairs)
    assert "start" not in meta  # caller's dict is not mutated


if __name__ == "__main__":
    test_pretraining_overlap_steps_by_half_window()
    test_evaluation_windows_do_not_overlap()
    test_short_tail_is_dropped_not_padded()
    test_bad_inputs_raise()
    test_metadata_is_copied_with_start_index()
    print("all windowing tests passed")
