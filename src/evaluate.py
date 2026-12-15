"""Evaluate on the test set: metrics, object-size breakdown, misalignment stress test.

Run from the repo root, e.g.:
    python src/evaluate.py --run-name model_a                   # test metrics + speed
    python src/evaluate.py --run-name model_b --objects         # detection rate by building size
    python src/evaluate.py --run-name baseline0 --shift-sweep   # F1 vs. misalignment
"""
import argparse
import json
import time
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from baseline import difference_image, predict
from dataset import LevirCDDataset, list_pairs, load_pair, to_tensor
from metrics import confusion_counts, object_matches, scores_from_counts
from models import build_model, count_parameters
from shift import random_offset, shift_image

M2_PER_PIXEL = 0.25  # 0.5 m x 0.5 m
SHIFTS = [0, 2, 4, 8, 16]
Predictor = Callable[[np.ndarray, np.ndarray], np.ndarray]


def pick_device() -> torch.device:
    """CUDA GPU if there is one, else Apple GPU, else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_model(run_dir: Path, device: torch.device) -> tuple[torch.nn.Module, dict]:
    """Rebuild the model named in the run's config.json and load its best weights."""
    config = json.loads((run_dir / "config.json").read_text())
    model = build_model(config["model"], pretrained=False)
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device, weights_only=True))
    return model.to(device).eval(), config


@torch.no_grad()
def change_scores(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    """Pixel metrics of the change class over every tile in the loader (threshold 0.5, no tuning)."""
    model.eval()
    tp = fp = fn = 0
    for pre, post, mask in loader:
        with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            logits = model(pre.to(device), post.to(device))
        pred = (logits > 0).cpu().numpy()  # logit > 0  <=>  sigmoid > 0.5
        t, f, n = confusion_counts(pred, mask.numpy())
        tp, fp, fn = tp + t, fp + f, fn + n
    return scores_from_counts(tp, fp, fn)


@torch.no_grad()
def ms_per_tile(model: torch.nn.Module, dataset: LevirCDDataset, device: torch.device, n_tiles: int = 20) -> float:
    """Average forward-pass time for one 1024x1024 tile (data loading excluded).

    Reads tiles straight from the dataset: stopping a multi-worker DataLoader half-way can
    leave its worker processes hanging on macOS.
    """
    times = []
    for i in range(n_tiles + 3):
        pre, post, _ = dataset[i]
        pre, post = pre[None].to(device), post[None].to(device)  # add the batch dimension
        if device.type == "cuda":
            torch.cuda.synchronize()
        start = time.perf_counter()
        with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
            model(pre, post)
        if device.type == "cuda":
            torch.cuda.synchronize()  # GPU calls are asynchronous: wait before stopping the clock
        if i >= 3:  # the first passes include one-off warm-up costs
            times.append(time.perf_counter() - start)
    return 1000 * sum(times) / len(times)


@torch.no_grad()
def predict_tile(model: torch.nn.Module, pre: np.ndarray, post: np.ndarray, device: torch.device) -> np.ndarray:
    """Binary change mask (threshold 0.5) for one full uint8 RGB tile pair."""
    with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
        logits = model(to_tensor(pre)[None].to(device), to_tensor(post)[None].to(device))
    return (logits[0, 0] > 0).cpu().numpy()


def make_predictor(run_name: str, checkpoint_dir: str, results_dir: str, device: torch.device) -> Predictor:
    """predict(pre, post) -> mask for a trained run, or for Baseline 0 with its val-chosen threshold."""
    if run_name == "baseline0":
        threshold = int(pd.read_csv(Path(results_dir) / "baseline0_test.csv")["threshold"][0])
        return lambda pre, post: predict(difference_image(pre, post), threshold)
    model, _ = load_model(Path(checkpoint_dir) / run_name, device)
    return lambda pre, post: predict_tile(model, pre, post, device)


def object_analysis(predict_fn: Predictor, root: str, results_dir: Path, run_name: str) -> pd.DataFrame:
    """Detection rate per size bucket, false-alarm objects, and per-tile errors (for the failure gallery)."""
    cutoffs = pd.read_csv(results_dir / "object_size_cutoffs.csv").iloc[0]  # from the train split (EDA)
    areas, detected, tiles, n_pred, n_false = [], [], [], 0, 0
    for name in list_pairs(root, "test"):
        pre, post, mask = load_pair(root, "test", name)
        pred = predict_fn(pre, post)
        a, d, p, f = object_matches(pred, mask)
        areas.append(a)
        detected.append(d)
        n_pred, n_false = n_pred + p, n_false + f
        tp, fp, fn = confusion_counts(pred, mask)
        tiles.append({"tile": name, "tp": tp, "fp": fp, "fn": fn, "error_pixels": fp + fn,
                      "missed_objects": int((~d).sum()), "false_alarm_objects": f})
    area_m2, detected = np.concatenate(areas) * M2_PER_PIXEL, np.concatenate(detected)
    small, medium = cutoffs["small_max_m2"], cutoffs["medium_max_m2"]
    buckets = {"small": (area_m2 < small, f"< {small:.0f}"),
               "medium": ((area_m2 >= small) & (area_m2 <= medium), f"{small:.0f}-{medium:.0f}"),
               "large": (area_m2 > medium, f"> {medium:.0f}"),
               "all": (np.ones_like(detected), "any")}
    rows = [{"bucket": b, "size_m2": label, "objects": int(sel.sum()), "detected": int(detected[sel].sum()),
             "detection_rate": detected[sel].mean()} for b, (sel, label) in buckets.items()]
    table = pd.DataFrame(rows)
    table.to_csv(results_dir / f"{run_name}_objects.csv", index=False, float_format="%.4f")
    pd.DataFrame([{"predicted_objects": n_pred, "false_alarm_objects": n_false,
                   "false_alarm_share": n_false / n_pred}]).to_csv(
        results_dir / f"{run_name}_false_alarms.csv", index=False, float_format="%.4f")
    pd.DataFrame(tiles).sort_values("error_pixels", ascending=False).to_csv(
        results_dir / f"{run_name}_per_tile.csv", index=False)
    print(table.to_string(index=False), f"\nfalse-alarm objects: {n_false} of {n_pred} predicted")
    return table


def shift_sweep(predict_fn: Predictor, root: str, seed: int = 0) -> pd.DataFrame:
    """Test scores when the after image is moved k pixels (k in SHIFTS) in a random direction.

    Each prediction is scored two ways:
    - before-map (main): the mask stays where it is, i.e. changes must be reported on the
      before image's grid, like updating an existing map. Columns without a prefix.
    - after-image: the mask moves with the after image. This isolates false alarms caused
      by the misalignment itself. Columns prefixed "after_".
    "ceiling_f1" is the before-map F1 of a perfect outline drawn on the shifted after image:
    the drop that comes purely from the geometry, whatever the model does.
    The rng is re-seeded for every k, so each tile moves in the same direction at every k
    and every model sees exactly the same shifted images.
    """
    rows = []
    for k in SHIFTS:
        rng = np.random.default_rng(seed)
        before, after, ceiling = np.zeros(3), np.zeros(3), np.zeros(3)
        for name in list_pairs(root, "test"):
            pre, post, mask = load_pair(root, "test", name)
            dx, dy = random_offset(k, rng)
            pred = predict_fn(pre, shift_image(post, dx, dy))
            moved_mask = shift_image(mask, dx, dy)
            before += confusion_counts(pred, mask)
            after += confusion_counts(pred, moved_mask)
            ceiling += confusion_counts(moved_mask, mask)
        rows.append({"shift_px": k, **scores_from_counts(*before),
                     **{f"after_{m}": v for m, v in scores_from_counts(*after).items()},
                     "ceiling_f1": scores_from_counts(*ceiling)["f1"]})
        print({key: round(v, 3) for key, v in rows[-1].items()}, flush=True)
    return pd.DataFrame(rows)


def main() -> None:
    """Default: results/<run-name>_test.csv (metrics, parameters, speed). Flags add the Phase 4 analyses."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-name", required=True, help="a folder in checkpoints/, or baseline0")
    parser.add_argument("--objects", action="store_true", help="detection rate by object size")
    parser.add_argument("--shift-sweep", action="store_true", help="F1 vs. misalignment of the after image")
    parser.add_argument("--data-root", default="data/raw")
    parser.add_argument("--checkpoint-dir", default="checkpoints")
    parser.add_argument("--results-dir", default="results")
    args = parser.parse_args()

    device = pick_device()
    results_dir = Path(args.results_dir)
    if args.objects or args.shift_sweep:
        predict_fn = make_predictor(args.run_name, args.checkpoint_dir, args.results_dir, device)
        if args.objects:
            object_analysis(predict_fn, args.data_root, results_dir, args.run_name)
        if args.shift_sweep:
            sweep = shift_sweep(predict_fn, args.data_root)
            sweep.to_csv(results_dir / f"{args.run_name}_shift_sweep.csv", index=False, float_format="%.4f")
        return

    model, config = load_model(Path(args.checkpoint_dir) / args.run_name, device)
    test_set = LevirCDDataset(args.data_root, "test")
    # Worker processes speed up loading on the Linux GPU machine; on macOS they hang at exit.
    loader = DataLoader(test_set, batch_size=1, num_workers=2 if device.type == "cuda" else 0)
    row = {
        "model": args.run_name,
        **change_scores(model, loader, device),
        "params_millions": count_parameters(model) / 1e6,
        "ms_per_tile": ms_per_tile(model, test_set, device),
        "device": torch.cuda.get_device_name() if device.type == "cuda" else device.type,
    }
    pd.DataFrame([row]).to_csv(Path(args.results_dir) / f"{args.run_name}_test.csv", index=False, float_format="%.4f")
    print(row)


if __name__ == "__main__":
    main()
