"""Baseline 0: pixel differencing + one threshold chosen on val. No learning at all.

Run from the repo root:  python src/baseline.py
"""
import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from dataset import list_pairs, load_pair
from metrics import confusion_counts, scores_from_counts

# Fixed 5x5 opening (2.5 m at 0.5 m/pixel): removes isolated noisy pixels. Not tuned.
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
THRESHOLDS = range(5, 256, 5)


def difference_image(pre: np.ndarray, post: np.ndarray) -> np.ndarray:
    """|post - pre| per pixel, averaged over R, G and B into one grayscale uint8 image."""
    diff = np.abs(post.astype(np.int16) - pre.astype(np.int16))
    return diff.mean(axis=2).astype(np.uint8)


def predict(diff: np.ndarray, threshold: int) -> np.ndarray:
    """Mark pixels whose difference exceeds the threshold as change, then clean up with an opening."""
    mask = (diff > threshold).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, KERNEL)


def load_split(root: str, split: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Difference images and ground-truth masks for every tile of a split."""
    diffs, masks = [], []
    for name in list_pairs(root, split):
        pre, post, mask = load_pair(root, split, name)
        diffs.append(difference_image(pre, post))
        masks.append(mask)
    return diffs, masks


def evaluate(diffs: list[np.ndarray], masks: list[np.ndarray], threshold: int) -> dict[str, float]:
    """Pixel metrics over all tiles together (counts summed, not averaged per tile)."""
    tp = fp = fn = 0
    for diff, mask in zip(diffs, masks):
        t, f, n = confusion_counts(predict(diff, threshold), mask)
        tp, fp, fn = tp + t, fp + f, fn + n
    return scores_from_counts(tp, fp, fn)


def ms_per_tile(root: str, threshold: int, n_tiles: int = 20) -> float:
    """Average time (CPU) to turn one before/after pair into a change mask, file loading excluded."""
    times = []
    for name in list_pairs(root, "test")[:n_tiles]:
        pre, post, _ = load_pair(root, "test", name)
        start = time.perf_counter()
        predict(difference_image(pre, post), threshold)
        times.append(time.perf_counter() - start)
    return 1000 * sum(times) / len(times)


def main() -> None:
    """Pick the F1-best threshold on val, then report test metrics once with that threshold."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="data/raw")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()
    out = Path(args.out_dir)

    val_diffs, val_masks = load_split(args.data_root, "val")
    sweep = pd.DataFrame([{"threshold": t, **evaluate(val_diffs, val_masks, t)} for t in THRESHOLDS])
    sweep.to_csv(out / "baseline0_val_sweep.csv", index=False)
    best = int(sweep.loc[sweep["f1"].idxmax(), "threshold"])
    print(f"best val threshold: {best} (val F1 {sweep['f1'].max():.3f})")

    test_diffs, test_masks = load_split(args.data_root, "test")
    result = {"model": "baseline0", "threshold": best, **evaluate(test_diffs, test_masks, best),
              "params_millions": 0.0, "ms_per_tile": ms_per_tile(args.data_root, best), "device": "cpu"}
    pd.DataFrame([result]).to_csv(out / "baseline0_test.csv", index=False, float_format="%.4f")
    print("test:", {k: round(v, 4) if isinstance(v, float) else v for k, v in result.items()})


if __name__ == "__main__":
    main()
