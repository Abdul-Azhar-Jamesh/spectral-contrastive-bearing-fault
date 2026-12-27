import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.few_shot import LABELS, sample_support


def make_pool():
    # Synthetic pool mirroring the real structure: 4 classes, several
    # source files per class, training loads (0/1/2 HP) only.
    pool = []
    for label, n_files in [("normal", 3), ("outer_race", 9),
                           ("inner_race", 12), ("ball", 12)]:
        for file_index in range(n_files):
            for window_index in range(60):
                pool.append((
                    f"{label}-{file_index}-{window_index}",
                    {"label": label, "file": f"{label}{file_index}",
                     "load": file_index % 3},
                ))
    return pool


def test_exactly_k_per_class_no_repeats():
    for k in (5, 10, 50):
        support = sample_support(make_pool(), k, seed=42)
        assert Counter(m["label"] for _, m in support) == {
            label: k for label in LABELS}
        assert len({window for window, _ in support}) == len(support)
        assert all(m["load"] != 3 for _, m in support)


def test_spread_across_source_files():
    support = sample_support(make_pool(), 5, seed=42)
    # 5 picks from 12 inner-race files: 5 distinct files, not clustered.
    assert len({m["file"] for _, m in support
                if m["label"] == "inner_race"}) == 5


def test_same_seed_same_draw():
    assert sample_support(make_pool(), 5, seed=7) == \
        sample_support(make_pool(), 5, seed=7)
    assert sample_support(make_pool(), 5, seed=7) != \
        sample_support(make_pool(), 5, seed=8)


def test_bad_pools_raise():
    bad_pools = [
        # A test-load window in the pool would leak the unseen load.
        [(None, {"label": "normal", "file": 100, "load": 3})],
        # Missing classes must not silently give a smaller support set.
        [(None, {"label": "normal", "file": 97, "load": 0})],
        # Metadata without label/file/load.
        [(None, {"label": "normal"})],
    ]
    for pool in bad_pools:
        try:
            sample_support(pool, 1, seed=0)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {pool}")
    for k in (0, -1, 10_000):  # non-positive, and more than the pool has
        try:
            sample_support(make_pool(), k, seed=0)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for k={k}")


if __name__ == "__main__":
    test_exactly_k_per_class_no_repeats()
    test_spread_across_source_files()
    test_same_seed_same_draw()
    test_bad_pools_raise()
    print("all few-shot sampler tests passed")
