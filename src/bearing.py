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


def fault_bands(rpm, n_harmonics=3, max_hz=6000.0,
                min_half_width_hz=15.0, rel_half_width=0.05):
    """Return merged (low_hz, high_hz) fault bands around the harmonics.

    Half-width per centre is max(min_half_width_hz, rel_half_width * centre),
    approved 30 Dec 2026 as max(15 Hz, 5% of centre): 15 Hz clears the Hann
    main lobe (about +/-11.7 Hz at 5.86 Hz bin spacing), and 5% scales with
    centre frequency to cover slip/speed error at higher harmonics. Bands
    are clipped to 0..max_hz and overlapping bands merge (e.g. BPFO 3x and
    BPFI 2x are only ~2.3 Hz apart at 1797 rpm). At 1797 rpm this keeps
    about 278 Hz (4.6% of 0-6 kHz) in 7 merged bands.
    """
    if rpm <= 0:
        raise ValueError(f"rpm must be positive, got {rpm}")
    if min_half_width_hz <= 0 or rel_half_width < 0:
        raise ValueError("half widths must be positive / non-negative")
    raw = []
    for centres in fault_harmonics(rpm, n_harmonics, max_hz).values():
        for centre in centres:
            half_width = max(min_half_width_hz, rel_half_width * centre)
            raw.append((max(0.0, centre - half_width),
                        min(max_hz, centre + half_width)))
    raw.sort()
    merged = []
    for low, high in raw:
        if merged and low <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], high))
        else:
            merged.append((low, high))
    return merged
