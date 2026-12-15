"""Pixel-level and object-level metrics for the change class."""
import cv2
import numpy as np


def confusion_counts(pred: np.ndarray, target: np.ndarray) -> tuple[int, int, int]:
    """Count true positives, false positives and false negatives of the change class.

    pred and target are binary arrays of the same shape (1 = change). True negatives are
    not needed: with ~95% unchanged pixels they would swamp every metric.
    """
    pred = pred.astype(bool)
    target = target.astype(bool)
    tp = int(np.logical_and(pred, target).sum())
    fp = int(np.logical_and(pred, ~target).sum())
    fn = int(np.logical_and(~pred, target).sum())
    return tp, fp, fn


def scores_from_counts(tp: int, fp: int, fn: int) -> dict[str, float]:
    """Precision, recall, F1 and IoU of the change class from summed counts.

    Sum the counts over ALL test images first, then call this once. Averaging per-image
    scores instead would let tiles with almost no change count as much as busy tiles.
    """
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / (tp + fn) if tp + fn > 0 else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else 0.0
    iou = tp / (tp + fp + fn) if tp + fp + fn > 0 else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "iou": iou}


def object_matches(pred: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Object-level view of one tile. An object is a connected component (8-connectivity).

    Returns (areas, detected, n_pred_objects, n_false_alarms):
    - areas[i]: pixel count of ground-truth object i
    - detected[i]: True if at least 50% of its pixels are predicted as change
    - n_false_alarms: predicted objects that touch no ground-truth change pixel at all
    """
    pred = pred.astype(np.uint8)
    target = target.astype(np.uint8)
    n_gt, gt_labels = cv2.connectedComponents(target, connectivity=8)
    # bincount sums, for every object label, its pixel count and how many of them were predicted.
    areas = np.bincount(gt_labels.ravel(), minlength=n_gt)[1:]
    hits = np.bincount(gt_labels.ravel(), weights=pred.ravel(), minlength=n_gt)[1:]
    detected = hits >= 0.5 * areas

    n_pred, pred_labels = cv2.connectedComponents(pred, connectivity=8)
    overlap = np.bincount(pred_labels.ravel(), weights=target.ravel(), minlength=n_pred)[1:]
    return areas, detected, n_pred - 1, int((overlap == 0).sum())
