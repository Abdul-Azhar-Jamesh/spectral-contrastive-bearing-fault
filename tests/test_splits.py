import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.splits import split_by_load

LABELS = ["normal", "inner_race", "ball", "outer_race"]


def make_records():
    # One fake record per class per load, file numbers unique per record.
    return [
        (None, {"file": load * 10 + i, "label": label, "load": load})
        for load in range(4)
        for i, label in enumerate(LABELS)
    ]


def test_default_holds_out_3hp():
    train, test = split_by_load(make_records())
    assert {m["load"] for _, m in train} == {0, 1, 2}
    assert {m["load"] for _, m in test} == {3}  # absent from pre-training pool


def test_no_file_or_class_missing_on_either_side():
    train, test = split_by_load(make_records())
    assert not ({m["file"] for _, m in train} & {m["file"] for _, m in test})
    assert {m["label"] for _, m in train} == set(LABELS)
    assert {m["label"] for _, m in test} == set(LABELS)


def test_other_test_load_can_be_held_out():
    train, test = split_by_load(make_records(), test_load=1)
    assert {m["load"] for _, m in test} == {1}
    assert {m["load"] for _, m in train} == {0, 2, 3}


def test_bad_splits_raise():
    bad_inputs = [
        (make_records(), {"test_load": 9}),  # no such load
        ([r for r in make_records() if r[1]["load"] == 3], {}),  # no train side
        ([(None, {"label": "normal"})], {}),  # metadata missing load/file
        # Same source file claimed by two loads would leak across sides.
        ([(None, {"file": 105, "label": "inner_race", "load": 0}),
          (None, {"file": 105, "label": "inner_race", "load": 3})], {}),
    ]
    for records, kwargs in bad_inputs:
        try:
            split_by_load(records, **kwargs)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")


if __name__ == "__main__":
    test_default_holds_out_3hp()
    test_no_file_or_class_missing_on_either_side()
    test_other_test_load_can_be_held_out()
    test_bad_splits_raise()
    print("all split tests passed")
