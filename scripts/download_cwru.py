"""Download the CWRU .mat files used by this project to data/raw/.

Scope (see docs/DATASET.md): 12 kHz drive-end only, outer race at
6 o'clock only, all fault sizes that exist, loads 0-3 HP, plus the
normal baseline files 97-100. 48 files total.

Usage: python scripts/download_cwru.py
Files already present in data/raw/ are skipped.
"""

import urllib.request
from pathlib import Path

BASE_URL = "https://engineering.case.edu/sites/default/files/{}.mat"
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# File numbers per class; each list is loads 0, 1, 2, 3 HP in order.
FILES = {
    "normal": [97, 98, 99, 100],
    "inner_race_007": [105, 106, 107, 108],
    "ball_007": [118, 119, 120, 121],
    "outer_race_007": [130, 131, 132, 133],
    "inner_race_014": [169, 170, 171, 172],
    "ball_014": [185, 186, 187, 188],
    "outer_race_014": [197, 198, 199, 200],
    "inner_race_021": [209, 210, 211, 212],
    "ball_021": [222, 223, 224, 225],
    "outer_race_021": [234, 235, 236, 237],
    "inner_race_028": [3001, 3002, 3003, 3004],
    "ball_028": [3005, 3006, 3007, 3008],
    # No 0.028" drive-end outer race file exists.
}


def main():
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    total = sum(len(v) for v in FILES.values())
    done = skipped = failed = 0
    for label, numbers in FILES.items():
        for n in numbers:
            dest = RAW_DIR / f"{n}.mat"
            if dest.exists() and dest.stat().st_size > 0:
                skipped += 1
                continue
            url = BASE_URL.format(n)
            try:
                print(f"downloading {n}.mat ({label})")
                urllib.request.urlretrieve(url, dest)
                done += 1
            except Exception as e:
                failed += 1
                print(f"FAILED {n}.mat: {e}")
                dest.unlink(missing_ok=True)
    print(f"{total} files: {done} downloaded, {skipped} already present, {failed} failed")


if __name__ == "__main__":
    main()
