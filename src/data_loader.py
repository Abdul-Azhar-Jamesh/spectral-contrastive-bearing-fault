"""Load CWRU .mat files as 12 kHz drive-end signals with metadata.

Scope (see docs/DATASET.md): 12 kHz drive-end only, outer race at
6 o'clock only, all fault sizes that exist, loads 0-3 HP, plus the
normal baseline files 97-100. 48 files total.

Normal files are recorded at 48 kHz, so they are decimated to
12 kHz (anti-aliased, factor 4) inside this loader. Every caller
therefore always gets a 12 kHz signal.

Usage:
    signal, meta = load_file("data/raw/105.mat")
    records = load_all()  # list of (signal, meta), one per file
"""

from pathlib import Path

from scipy.io import loadmat
from scipy.signal import decimate

SAMPLE_RATE = 12000  # Hz, for every signal this module returns
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# Nominal motor speed per load (HP), used only when a file has no
# measured RPM. Such values are flagged with rpm_estimated=True.
NOMINAL_RPM = {0: 1797, 1: 1772, 2: 1750, 3: 1730}

# (label, fault size in inches, file numbers for loads 0, 1, 2, 3 HP)
_GROUPS = [
    ("normal", None, [97, 98, 99, 100]),
    ("inner_race", 0.007, [105, 106, 107, 108]),
    ("ball", 0.007, [118, 119, 120, 121]),
    ("outer_race", 0.007, [130, 131, 132, 133]),
    ("inner_race", 0.014, [169, 170, 171, 172]),
    ("ball", 0.014, [185, 186, 187, 188]),
    ("outer_race", 0.014, [197, 198, 199, 200]),
    ("inner_race", 0.021, [209, 210, 211, 212]),
    ("ball", 0.021, [222, 223, 224, 225]),
    ("outer_race", 0.021, [234, 235, 236, 237]),
    ("inner_race", 0.028, [3001, 3002, 3003, 3004]),
    ("ball", 0.028, [3005, 3006, 3007, 3008]),
    # No 0.028" drive-end outer race file exists.
]

FILE_INFO = {
    number: {"label": label, "fault_size": size, "load": load}
    for label, size, numbers in _GROUPS
    for load, number in enumerate(numbers)
}


def _prefix(number):
    """Variable-name prefix for a file, e.g. 97 -> 'X097', 105 -> 'X105'."""
    return f"X{number:03d}"


def _signal_key(data, number):
    """Pick the drive-end signal key, never guessing between two.

    The exact key wins first: 99.mat also contains file 98's signals
    (X098_DE_time), so a plain search for '_DE_time' could load the
    wrong recording. The 0.028" files (3001-3008) use unrelated
    names (X056, X048, ...), so fall back to the single '_DE_time'
    key when the exact name is absent. Anything else is an error.
    """
    exact = f"{_prefix(number)}_DE_time"
    if exact in data:
        return exact
    candidates = [k for k in data if k.endswith("_DE_time")]
    if len(candidates) == 1:
        return candidates[0]
    raise ValueError(
        f"{number}.mat: expected {exact} or one _DE_time key, "
        f"found {candidates or 'none'}"
    )


def load_file(path):
    """Load one .mat file. Returns (signal, metadata).

    signal is a 1-D float array at 12 kHz. metadata is a dict with
    file, label, fault_size (inches, None for normal), load (HP),
    sample_rate (Hz), rpm and rpm_estimated. Files 98, 99 and
    3001-3008 have no measured RPM; for those, rpm is the nominal
    speed for the load and rpm_estimated is True.
    """
    path = Path(path)
    try:
        number = int(path.stem)
    except ValueError:
        raise ValueError(f"not a CWRU file name: {path.name}") from None
    if number not in FILE_INFO:
        raise ValueError(f"{path.name} is not one of the 48 files in scope")

    data = loadmat(path)
    signal = data[_signal_key(data, number)].ravel().astype(float)

    info = FILE_INFO[number]
    if info["label"] == "normal":
        signal = decimate(signal, 4)  # 48 kHz -> 12 kHz, anti-aliased

    rpm_key = f"{_prefix(number)}RPM"
    if rpm_key in data:
        rpm, estimated = float(data[rpm_key].ravel()[0]), False
    else:
        rpm, estimated = float(NOMINAL_RPM[info["load"]]), True

    metadata = {
        "file": number,
        "label": info["label"],
        "fault_size": info["fault_size"],
        "load": info["load"],
        "sample_rate": SAMPLE_RATE,
        "rpm": rpm,
        "rpm_estimated": estimated,
    }
    return signal, metadata


def load_all(raw_dir=RAW_DIR):
    """Load every in-scope file in raw_dir, sorted by file number.

    Returns a list of (signal, metadata) pairs. Raises if a file
    is missing; run scripts/download_cwru.py first.
    """
    return [load_file(Path(raw_dir) / f"{n}.mat") for n in sorted(FILE_INFO)]
