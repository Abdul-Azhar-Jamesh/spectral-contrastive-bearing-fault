# Dataset: CWRU bearing faults (our scope)

Case Western Reserve University Bearing Data Center. A 2 HP motor with
seeded bearing faults (electro-discharge machining), vibration recorded
by accelerometers, motor loads 0-3 HP (1797, 1772, 1750, 1730 rpm).

## What we use (decided 22 Dec 2026)

- 12 kHz drive-end data only. Fan-end and 48 kHz are future work.
  One bearing geometry keeps the fault-band masking claim clean.
- All fault sizes that exist: 0.007, 0.014, 0.021, 0.028 inch.
- Outer race faults at the 6 o'clock position only.
- All four loads. Train/test split by load (no leakage).
- Normal baseline files 97-100 are 48 kHz, not 12 kHz. They must be
  decimated to 12 kHz with anti-aliasing before use, or the model can
  learn sampling rate instead of fault.
- There is no 0.028 inch drive-end outer race file. It does not exist.

## Files (48 total)

File numbers are loads 0, 1, 2, 3 HP in order.

| Class | Size | Files |
|---|---|---|
| Normal | - | 97, 98, 99, 100 |
| Inner race | 0.007" | 105, 106, 107, 108 |
| Ball | 0.007" | 118, 119, 120, 121 |
| Outer race @6 | 0.007" | 130, 131, 132, 133 |
| Inner race | 0.014" | 169, 170, 171, 172 |
| Ball | 0.014" | 185, 186, 187, 188 |
| Outer race @6 | 0.014" | 197, 198, 199, 200 |
| Inner race | 0.021" | 209, 210, 211, 212 |
| Ball | 0.021" | 222, 223, 224, 225 |
| Outer race @6 | 0.021" | 234, 235, 236, 237 |
| Inner race | 0.028" | 3001, 3002, 3003, 3004 |
| Ball | 0.028" | 3005, 3006, 3007, 3008 |
| Outer race @6 | 0.028" | none - does not exist |

Class counts are uneven: normal 4, outer race 12, inner race and ball
16 each. Balancing order (decided 23 Dec): split by load first, cap
windows per file, stratified few-shot label sampling, stratified
batches in pre-training as a helper only.

## Download

    python scripts/download_cwru.py

Downloads the 48 .mat files to data/raw/. Files already present are
skipped. data/ is gitignored; the data itself is never committed.

## Traps for the loader (next step)

- The variable inside 3001.mat is X056_DE_time, not X3001_DE_time.
  Find the key ending in _DE_time; do not build the name from the
  file number.
- Normal files need 48 -> 12 kHz decimation (see above).

Source: CWRU Bearing Data Center, 12k drive-end bearing fault data
(engineering.case.edu/bearingdatacenter), checked 23 Dec 2026.
