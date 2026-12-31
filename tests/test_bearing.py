import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bearing import (
    BALL_DIAMETER_MM,
    CONTACT_ANGLE_DEG,
    FAULT_MULTIPLES,
    NUM_BALLS,
    PITCH_DIAMETER_MM,
    fault_bands,
    fault_frequencies,
    fault_harmonics,
    geometry_multiples,
)

EXPECTED = {"BPFO": 3.585, "BPFI": 5.415, "FTF": 0.3983, "BSF": 2.357}


def test_multiples_match_published_cwru_values():
    for name, value in EXPECTED.items():
        assert abs(FAULT_MULTIPLES[name] - value) < 1e-9, (
            f"{name} is {FAULT_MULTIPLES[name]}, expected {value}"
        )


def test_bsf_is_not_2xbsf():
    assert abs(FAULT_MULTIPLES["BSF"] - 4.7135) > 0.1, (
        "BSF is set to 4.7135, which is 2xBSF, not BSF (2.357)"
    )


def test_frequencies_scale_with_rpm():
    freqs = fault_frequencies(1797)  # 0 HP load speed
    assert abs(freqs["BPFO"] - 3.585 * 1797 / 60) < 1e-6


def test_geometry_constants():
    # SKF 6205-2RS JEM, drive end.
    assert NUM_BALLS == 9
    assert BALL_DIAMETER_MM == 7.94
    assert PITCH_DIAMETER_MM == 39.04
    assert CONTACT_ANGLE_DEG == 0.0


def test_geometry_multiples_match_published_cwru_values():
    derived = geometry_multiples()
    for name, value in EXPECTED.items():
        assert abs(derived[name] - value) < 0.001, (
            f"geometry-derived {name} is {derived[name]}, expected ~{value}"
        )


def test_harmonics_default_three():
    harmonics = fault_harmonics(1797)  # 0 HP load speed
    for name, fundamental in fault_frequencies(1797).items():
        assert harmonics[name] == [
            fundamental,
            2 * fundamental,
            3 * fundamental,
        ], name
    # Spot-check against the verified 1797 rpm values.
    assert abs(harmonics["BPFI"][0] - 162.2) < 0.1
    assert abs(harmonics["BPFO"][2] - 322.1) < 0.1


def test_harmonics_capped_below_nyquist():
    harmonics = fault_harmonics(1797, n_harmonics=100)
    for values in harmonics.values():
        assert values and all(v < 6000.0 for v in values)


def test_harmonics_rejects_bad_inputs():
    for bad_rpm, bad_n in [(0, 3), (-1, 3), (1797, 0)]:
        try:
            fault_harmonics(bad_rpm, n_harmonics=bad_n)
        except ValueError:
            continue
        raise AssertionError(f"no ValueError for rpm={bad_rpm}, n={bad_n}")


def test_fault_bands_1797_rpm():
    bands = fault_bands(1797)  # 0 HP load speed
    assert len(bands) == 7, bands
    kept = sum(high - low for low, high in bands)
    assert abs(kept - 278) < 2, kept  # about 4.6% of 0-6 kHz
    assert bands[0][0] == 0.0  # low edge clipped at 0
    assert all(low < high <= 6000.0 for low, high in bands)
    # Sorted and non-overlapping after merging.
    assert all(bands[i][1] < bands[i + 1][0] for i in range(len(bands) - 1))
    # BPFO 3x (322.1 Hz) and BPFI 2x (324.4 Hz) merge into one band.
    assert any(low < 322.1 and high > 324.4 for low, high in bands)


def test_fault_bands_1730_rpm_test_load():
    bands = fault_bands(1730)  # 3 HP held-out load speed
    assert len(bands) == 7, bands
    kept = sum(high - low for low, high in bands)
    assert abs(kept - 273) < 2, kept  # about 4.5% of 0-6 kHz


def test_fault_bands_rejects_bad_inputs():
    for kwargs in [{"rpm": 0}, {"rpm": -1},
                   {"rpm": 1797, "min_half_width_hz": 0},
                   {"rpm": 1797, "rel_half_width": -0.1}]:
        try:
            fault_bands(**kwargs)
        except ValueError:
            continue
        raise AssertionError(f"no ValueError for {kwargs}")


if __name__ == "__main__":
    test_geometry_constants()
    test_geometry_multiples_match_published_cwru_values()
    test_multiples_match_published_cwru_values()
    test_bsf_is_not_2xbsf()
    test_frequencies_scale_with_rpm()
    test_harmonics_default_three()
    test_harmonics_capped_below_nyquist()
    test_harmonics_rejects_bad_inputs()
    test_fault_bands_1797_rpm()
    test_fault_bands_1730_rpm_test_load()
    test_fault_bands_rejects_bad_inputs()
    print("all fault-frequency tests passed")
