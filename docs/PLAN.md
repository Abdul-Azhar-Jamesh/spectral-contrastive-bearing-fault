# Daily plan: 22 Dec 2026 - 20 Jan 2027 (half the project)

One small part per day. Half done by 20 Jan means: data pipeline, fault
bands, masking, encoder and contrastive loss working end to end on a small
sample. Full training, baselines (TS2Vec, SimMTM, SpecAugment, supervised
CNN) and 5/10/50-shot results are the second half, after 20 Jan.

- [x] Dec 22: repo, README, plan
- [ ] Dec 23: CWRU dataset notes + download script skeleton
- [ ] Dec 24: .mat file loader
- [ ] Dec 25: signal windowing (fixed-length segments)
- [ ] Dec 26: train/test split by load (no leakage)
- [ ] Dec 27: few-shot sampler (5/10/50 labels)
- [ ] Dec 28: FFT spectrum helper + plot
- [ ] Dec 29: bearing geometry constants (SKF 6205)
- [ ] Dec 30: BPFO/BPFI/BSF/FTF calculation
- [ ] Dec 31: fault-band ranges from rpm
- [ ] Jan 1: spectral masking (hide non-fault bands)
- [ ] Jan 2: masking tests (fault peaks preserved)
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
