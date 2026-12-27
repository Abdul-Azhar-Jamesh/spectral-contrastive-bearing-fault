"""Few-shot support sampler: exactly k labelled windows per class.

Approved 26 Dec 2026: support is drawn seed-repeatably from the
non-overlapping training pool (0/1/2 HP), spread round-robin across
source files so fault sizes and loads are covered as evenly as k
allows, instead of clustering in one recording. Any window from the
held-out test load (3 HP) in the pool is hard-rejected, so the
support set can never leak the unseen test load. The query set is
not touched here: it stays all held-out-load windows, scored later
with macro F1 (the test set is imbalanced, so plain accuracy would
flatter the majority classes).

Usage:
    train, test = split_by_load(windows)       # src.splits, 3 HP out
    support = sample_support(train, k=5, seed=42)   # 5 per class
    support = sample_support(train, k=50, seed=42)  # 50 per class
    query = test                               # all test windows
"""

import random
from collections import defaultdict

LABELS = ("normal", "inner_race", "ball", "outer_race")
TEST_LOAD = 3  # HP, held out as the unseen test load (see src.splits)


def sample_support(windows, k, seed, test_load=TEST_LOAD):
    """Return exactly k windows per class from a training-load pool.

    ``windows`` is a list of (window, metadata) pairs as produced by
    src.windowing.windows_with_metadata after src.splits.split_by_load,
    with non-overlapping windows so support examples are independent.
    Within each class, windows are taken round-robin across source
    files (file order and within-file order shuffled by ``seed``), so
    the same seed always gives the same support set and different
    seeds give different draws for repeated few-shot runs.

    Raises ValueError if k is not positive, if any window comes from
    ``test_load``, if a class is missing, or if a class has fewer
    than k windows in the pool.
    """
    if k <= 0:
        raise ValueError(f"k must be positive, got {k}")

    by_class_file = defaultdict(lambda: defaultdict(list))
    for window, metadata in windows:
        if not {"label", "file", "load"} <= metadata.keys():
            raise ValueError(
                f"window metadata needs label, file and load: {metadata}")
        if metadata["load"] == test_load:
            raise ValueError(
                "support pool contains test-load windows; split first "
                "(src.splits.split_by_load)")
        by_class_file[metadata["label"]][metadata["file"]].append(
            (window, metadata))

    missing = [label for label in LABELS if label not in by_class_file]
    if missing:
        raise ValueError(f"support pool is missing classes: {missing}")

    rng = random.Random(seed)
    support = []
    for label in LABELS:
        files = list(by_class_file[label].values())
        for file_windows in files:
            rng.shuffle(file_windows)
        rng.shuffle(files)
        picked, depth = [], 0
        while len(picked) < k:
            progressed = False
            for file_windows in files:
                if depth < len(file_windows) and len(picked) < k:
                    picked.append(file_windows[depth])
                    progressed = True
            if not progressed:
                raise ValueError(
                    f"only {len(picked)} {label} windows in pool, need {k}")
            depth += 1
        support.extend(picked)
    return support
