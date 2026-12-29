import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.bearing import (
    BALL_DIAMETER_MM,
    CONTACT_ANGLE_DEG,
    FAULT_MULTIPLES,
    NUM_BALLS,
    PITCH_DIAMETER_MM,
    fault_frequencies,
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


if __name__ == "__main__":
    test_geometry_constants()
    test_geometry_multiples_match_published_cwru_values()
    test_multiples_match_published_cwru_values()
    test_bsf_is_not_2xbsf()
    test_frequencies_scale_with_rpm()
    print("all fault-frequency tests passed")
