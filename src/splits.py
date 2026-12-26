"""Train/test split by load, so the test load is truly unseen.

Approved 25 Dec 2026: hold out 3 HP as the unseen test load and
train on 0/1/2 HP. The test load is excluded from pre-training too,
not just from the labelled set: if unlabelled signals from the test
load were used in pre-training, it would not be an unseen-load test.
Few-shot support labels (5/10/50 per class) are pooled from the
training loads for the same reason, and because one load holds only
59 non-overlapping normal windows, too few for 50-shot support plus
a query set. Splitting by load also means no recording appears on
both sides, so overlapping windows cannot leak across the split.

Usage:
    train, test = split_by_load(load_all())  # test load defaults to 3 HP
    pretrain_pool = train  # test load never enters pre-training
"""

TEST_LOAD = 3  # HP, held out as the unseen test load


def split_by_load(records, test_load=TEST_LOAD):
    """Split (signal_or_window, metadata) records by load.

    Returns (train, test): test holds every record whose metadata
    load equals ``test_load``, train holds the rest. Works on whole
    files from src.data_loader.load_all and on windows from
    src.windowing.windows_with_metadata, since both carry the same
    metadata dict. Raises ValueError if either side would be empty
    or if one source file appears on both sides.
    """
    train, test = [], []
    for record in records:
        metadata = record[1]
        if "load" not in metadata or "file" not in metadata:
            raise ValueError(f"record metadata needs load and file: {metadata}")
        (test if metadata["load"] == test_load else train).append(record)

    if not test:
        raise ValueError(f"no records with test load {test_load} HP")
    if not train:
        raise ValueError(f"no training records outside test load {test_load} HP")

    shared = {r[1]["file"] for r in train} & {r[1]["file"] for r in test}
    if shared:
        raise ValueError(f"source files on both sides of split: {sorted(shared)}")
    return train, test
