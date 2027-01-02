# Daily plan: 22 Dec 2026 - 20 Jan 2027 (half the project)

One small part per day. Half done by 20 Jan means: data pipeline, fault
bands, masking, encoder and contrastive loss working end to end on a small
sample. Full training, baselines (TS2Vec, SimMTM, SpecAugment, supervised
CNN) and 5/10/50-shot results are the second half, after 20 Jan.

- [x] Dec 22: repo, README, plan
- [x] Dec 23: CWRU dataset notes + download script skeleton
- [x] Dec 24: .mat file loader
- [x] Dec 25: signal windowing (fixed-length segments)
- [x] Dec 26: train/test split by load (no leakage)
- [x] Dec 27: few-shot sampler (5/10/50 labels)
- [x] Dec 28: FFT spectrum helper + plot
- [x] Dec 29: bearing geometry constants (SKF 6205) + BPFO/BPFI/BSF/FTF calculation
- [x] Dec 30: fault-frequency harmonics (2x/3x)
- [x] Dec 31: fault-band ranges from rpm
- [x] Jan 1: spectral masking (hide non-fault bands)
- [x] Jan 2: masking tests (fault peaks preserved)
- [ ] Jan 3: two-view augmentation pipeline
- [ ] Jan 4: 1D-CNN encoder block
- [ ] Jan 5: BiLSTM head
- [ ] Jan 6: projection head
- [ ] Jan 7: NT-Xent contrastive loss
- [ ] Jan 8: loss tests on toy data
- [ ] Jan 9: pre-training loop skeleton
- [ ] Jan 10: checkpoint save/load
- [ ] Jan 11: linear-probe fine-tune skeleton
- [ ] Jan 12: metrics (accuracy, macro F1)
- [ ] Jan 13: config file + seed handling
- [ ] Jan 14: smoke test on synthetic signal
- [ ] Jan 15: EDA notebook: raw signals per class
- [ ] Jan 16: EDA notebook: spectra + fault peaks
- [ ] Jan 17: cleanup, docstrings, requirements
- [ ] Jan 18: README results placeholder + structure
- [ ] Jan 19: half-way review notes
- [ ] Jan 20: half-project checkpoint tag + summary

## Decisions
- 22 Dec: CWRU 12 kHz drive-end only, all fault sizes, all loads,
  train/test split by load. Fan-end and 48 kHz are future work.
  Reason: one bearing geometry keeps the fault-band masking claim clean.
- 22 Dec (Day 2 rules, approved): normal baseline files 97-100 are 48 kHz,
  decimate to 12 kHz anti-aliased; outer race 6 o'clock only; keep all
  sizes that exist, note no 0.028" drive-end outer race file.
# Novelty tests to add after Jan 20 (second half)

Core stays: CWRU 12 kHz drive-end only, all fault sizes, all loads.
These tests do not change the daily plan to Jan 20. They are for the
second half, when full training and baselines happen.

## 1. Masking ablation — proves the idea
Same encoder, same labels, same split, same seeds. Only masking changes.

| Row | Masking |
|---|---|
| Ours | Hide non-fault bands only, fault bands kept |
| Random | Hide the same % of spectrum, chosen at random |
| None | No spectral masking |
| Wrong bands | Hide the fault bands, keep the rest |

The "wrong bands" row is the strong one. If ours beats random but
wrong-bands also does well, the fault-band claim is weak. If ours wins
and wrong-bands drops, the physics is doing the work.

Keep the masked percentage equal in ours / random / wrong-bands,
otherwise the panel can say the difference is just "less masking".

## 2. Cross-load test — proves it generalises
Train on some loads, test on a load never seen.

Leakage trap: pre-training must also exclude the test load.
If unlabelled signals from the test load were used in pre-training,
it is not an unseen-load test, and a panel can fairly reject it.

## 3. Small-fault test — early detection story
Train on larger faults, test on the smallest 0.007" fault.

Same trap: exclude 0.007" files from pre-training too, or label the
result honestly as "seen in pre-training, few labels only".
Note: there is no 0.028" drive-end outer race file, so outer race
training sizes are 0.007 / 0.014 / 0.021 only.

## Skip for now
- Fan-end transfer: different bearing geometry, messy, easy to get wrong.
- 48 kHz harmonics: more compute, weak story gain.
Add fan-end only as a bonus if the core finishes early.

## Cost
About 3-4 extra days in the second half: 1 day ablation runs setup,
1 day cross-load, 1 day small-fault, 1 day tables/plots.
No extra days before Jan 20.
- 23 Dec (balancing, approved): split by load first; cap windows per file;
  stratified few-shot label sampling (5/10/50 per class); stratified
  batches in pre-training as helper only. Normal class has only 4 files,
  so variety is limited even after windowing.
- 23 Dec (Day 3 loader, approved): src/data_loader.py returns signal +
  metadata (label, size, load, rpm); normal decimated 48->12 kHz inside
  loader; missing RPM (98, 99, 3001-3008) filled nominal + flagged
  estimated; exact _DE_time key match first (99.mat also contains X098).
- 23 Dec: fault-frequency test prepared locally (src/bearing.py,
  tests/test_bearing.py), verified BPFO 3.585 BPFI 5.415 FTF 0.3983
  BSF 2.357, fails on 4.7135=2xBSF. Push with Dec 29-30 work.
- 24 Dec (Day 4 windowing, approved): 2048-sample windows; 50% overlap
  for pre-training, non-overlapping for evaluation; keep all windows,
  stratified batches + class weights for pre-training, cap per class
  only for labelled few-shot sets. (Counts: normal 409 windows total
  vs ~1,878 inner/ball, 1:3:4:4 per load after per-file cap.)
- 25 Dec (Day 5 load split, approved): hold out 3 HP as unseen test load;
  few-shot 5/10/50 labels pooled from training loads (0/1/2 HP), not
  from test load; test load excluded from pre-training too. Reason:
  only 59 non-overlapping normal windows in one load, so 50-shot from
  test load would leave 9 to test on. Checks:
  ~/workspace/proactivity/Day5_load_split_checks.md
- 26 Dec (Day 6 few-shot sampler, approved): support drawn
  seed-repeatably from the non-overlapping training pool, exactly
  5/10/50 per class, spread round-robin across source files so fault
  sizes/loads are covered; any 3 HP test-load window in the pool is
  hard-rejected. Query stays all 709 held-out-load windows, scored
  with macro F1. Train pool: 147 normal / 531 outer race / 707 inner
  race / 707 ball windows.
- 28 Dec (Day 7 FFT helper, approved): mean removed, Hann window,
  one-sided FFT, 2048-sample window = 1025 bins about 5.86 Hz apart
  over 0-6 kHz, magnitude scaled so a sine peak reads as its amplitude.
-  28 Dec (Day 8 bearing, approved): push whole src/bearing.py on
  Dec 29 - SKF 6205 geometry constants (9 balls, 7.94 mm ball,
  39.04 mm pitch, 0 deg) plus fault_frequencies(rpm); geometry-derived
  multiples match CWRU BPFO 3.585 / BPFI 5.415 / BSF 2.357 / FTF 0.3983.
  Dec 30 is then fault-frequency harmonics (2x/3x).
- 29 Dec (Day 9 harmonics, approved): 3 harmonics, not 5.
  fault_harmonics(rpm, n_harmonics=3, max_hz=6000) returns centre
  frequencies [f, 2f, 3f] per fault, capped below Nyquist; band
  width stays a masking-day decision.
- 30 Dec (Day 10 fault bands, approved): fault_bands(rpm) returns merged
  (low, high) ranges around the 3 harmonics per fault, half-width
  max(15 Hz, 5% of centre), clipped to 0-6000 Hz, overlaps merged.
  At 1797 rpm: 7 bands, about 278 Hz kept (4.6% of 0-6 kHz).
- 31 Dec (Day 11 masking, approved): src/masking.py hard-zeroes bins
  outside fault_bands(rpm), full 1025-bin spectrum kept (49 bins kept
  at 1797 rpm, 46 at 1730 rpm). Optional keep_mask lets the ablation
  random / wrong-bands rows keep the same ~49 bins elsewhere, so the
  masked percentage stays equal across rows.
- 1 Jan (Day 12 masking tests, approved): tests/test_masking.py only,
  no new feature code. Covers kept bins unchanged / rest exactly 0,
  49 bins at 1797 rpm and 46 at 1730 rpm, fault peak preserved while
  an off-band peak is hidden, custom keep_mask with the same 49-bin
  count for the ablation rows, bad inputs raising, input unmodified.
