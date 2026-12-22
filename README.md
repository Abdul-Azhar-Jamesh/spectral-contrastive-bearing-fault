# Spectral Contrastive Learning for Few-Shot Bearing Fault Diagnosis

Time Series Analysis project. Team: Abdul Azhar Jamesh, B S V Vinayak, Deepak Prabhu, Pranesh M.

Bearings fail often and fault labels are costly to get. This project learns from
unlabelled CWRU vibration signals first, then names the fault with only a few
labels (5 / 10 / 50 per class).

Idea: every bearing fault shows as peaks in the vibration spectrum
(BPFO, BPFI, BSF, FTF). Standard augmentation can delete those peaks.
We hide only non-fault frequency bands during contrastive pre-training,
so the model learns without losing the fault signature.

## Plan

Small parts are pushed daily. By 20 Jan 2027 about half the project should
be done: data pipeline, fault-band calculation, spectral masking, encoder,
and contrastive loss. Training runs, baselines and results come after.

See `docs/PLAN.md` for the day-by-day plan and progress.
