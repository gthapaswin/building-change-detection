"""Checks the change-class metrics on tiny examples worked out by hand."""
import numpy as np
import pytest

from metrics import confusion_counts, object_matches, scores_from_counts


def test_hand_made_example() -> None:
    """3x3 example: 2 hits, 1 false alarm, 1 miss."""
    target = np.array([[1, 1, 0],
                       [0, 1, 0],
                       [0, 0, 0]])
    pred = np.array([[1, 1, 1],
                     [0, 0, 0],
                     [0, 0, 0]])
    tp, fp, fn = confusion_counts(pred, target)
    assert (tp, fp, fn) == (2, 1, 1)
    s = scores_from_counts(tp, fp, fn)
    assert s["precision"] == pytest.approx(2 / 3)
    assert s["recall"] == pytest.approx(2 / 3)
    assert s["f1"] == pytest.approx(2 / 3)   # 2*2 / (2*2 + 1 + 1)
    assert s["iou"] == pytest.approx(2 / 4)  # 2 / (2 + 1 + 1)


def test_counts_are_summed_over_images_not_averaged() -> None:
    """A busy tile and a nearly-empty tile: the pooled F1 differs from the mean of per-tile F1s."""
    busy_t, busy_p = np.ones(10), np.ones(10)           # 10 hits
    empty_t, empty_p = np.zeros(10), np.eye(1, 10)[0]   # 1 false alarm
    counts = np.add(confusion_counts(busy_p, busy_t), confusion_counts(empty_p, empty_t))
    assert scores_from_counts(*counts)["f1"] == pytest.approx(20 / 21)


def test_no_change_anywhere_gives_zero_not_crash() -> None:
    """Empty prediction and empty target must not divide by zero."""
    s = scores_from_counts(*confusion_counts(np.zeros(5), np.zeros(5)))
    assert s == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "iou": 0.0}


def test_object_matches() -> None:
    """Two true objects (one half-found, one missed) and one prediction floating in empty space."""
    target = np.zeros((8, 8), dtype=np.uint8)
    target[0:2, 0:2] = 1          # object A: 4 px
    target[5:7, 5:8] = 1          # object B: 6 px
    pred = np.zeros_like(target)
    pred[0:2, 0] = 1              # 2 of A's 4 px -> exactly 50% -> detected
    pred[5, 5] = 1                # 1 of B's 6 px -> missed
    pred[0, 6] = 1                # touches no true change -> false alarm
    areas, detected, n_pred, n_false = object_matches(pred, target)
    assert areas.tolist() == [4, 6]
    assert detected.tolist() == [True, False]
    assert (n_pred, n_false) == (3, 1)
