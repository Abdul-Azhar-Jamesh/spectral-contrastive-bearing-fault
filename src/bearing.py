"""CWRU drive-end bearing geometry and fault frequencies.

Drive-end bearing: SKF 6205-2RS JEM.
Geometry: 9 balls, ball diameter 7.94 mm (0.3126 in),
pitch diameter 39.04 mm (1.537 in), contact angle 0 degrees.

Fault frequencies are multiples of shaft speed (rpm / 60).
Published CWRU values: BPFO 3.585, BPFI 5.415, FTF 0.3983, BSF 2.357.
Multiples derived from the geometry above match those values
(BPFO 3.5848, BPFI 5.4152, FTF 0.3983, BSF 2.3567).
Note: 4.7135 is 2xBSF, not BSF itself - a common mistake.
Source: CWRU Bearing Data Center bearing information page,
checked 23 Dec 2026; geometry checked 28 Dec 2026.
"""

# SKF 6205-2RS JEM (drive end) geometry constants.
NUM_BALLS = 9
BALL_DIAMETER_MM = 7.94
PITCH_DIAMETER_MM = 39.04
CONTACT_ANGLE_DEG = 0.0

FAULT_MULTIPLES = {
    "BPFO": 3.585,   # outer race
    "BPFI": 5.415,   # inner race
    "FTF": 0.3983,   # cage / fundamental train
    "BSF": 2.357,    # ball spin (4.7135 would be 2xBSF)
}


def geometry_multiples():
    """Fault-frequency multiples derived from the bearing geometry.

    Contact angle is 0, so cos(angle) = 1. With r = ball/pitch diameter:
    BPFO = n/2 (1 - r), BPFI = n/2 (1 + r), FTF = 1/2 (1 - r),
    BSF = pitch/(2 ball) (1 - r^2).
    """
    r = BALL_DIAMETER_MM / PITCH_DIAMETER_MM
    return {
        "BPFO": NUM_BALLS / 2 * (1 - r),
        "BPFI": NUM_BALLS / 2 * (1 + r),
        "FTF": 0.5 * (1 - r),
        "BSF": PITCH_DIAMETER_MM / (2 * BALL_DIAMETER_MM) * (1 - r * r),
    }


def fault_frequencies(rpm):
    """Return fault frequencies in Hz for a shaft speed in rpm."""
    shaft_hz = rpm / 60.0
    return {name: mult * shaft_hz for name, mult in FAULT_MULTIPLES.items()}


def fault_harmonics(rpm, n_harmonics=3, max_hz=6000.0):
    """Return {fault: [f, 2f, ..., n*f]} in Hz, capped below max_hz.

    Default is 3 harmonics (approved 29 Dec 2026): 4x/5x are weak and
    would widen later masking. max_hz defaults to Nyquist at 12 kHz
    sampling. These are plain centre frequencies; band width is a
    masking-day decision.
    """
    if rpm <= 0:
        raise ValueError(f"rpm must be positive, got {rpm}")
    if n_harmonics < 1:
        raise ValueError(f"n_harmonics must be >= 1, got {n_harmonics}")
    return {
        name: [k * f for k in range(1, n_harmonics + 1) if k * f < max_hz]
        for name, f in fault_frequencies(rpm).items()
    }
