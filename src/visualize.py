"""Tables and figures for the README.

Run from the repo root:  python src/visualize.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dataset import list_pairs, load_pair
from evaluate import load_model, pick_device, predict_tile

RESULTS = Path("results")
DATA_ROOT = "data/raw"
RUNS = {"model_a": "A: early fusion", "model_b": "B: Siamese"}
# Written after looking at the failure gallery (Phase 4). One line per tile.
HYPOTHESES = {
    "test_45.png": "Tightly packed rows of new houses: the narrow gaps between them get painted as change.",
    "test_80.png": "Some labelled houses already look built in the before image (label noise?); row gaps filled in.",
    "test_77.png": "Huge new store with a solar-panel roof looks nothing like a house roof: half of it is missed.",
    "test_82.png": "Storage buildings demolished and replaced: demolished footprints are missed (demolition is rare in training).",
    "test_21.png": "Apartment complex still under construction: half-built walls and bare ground are ambiguous.",
    "test_20.png": "New houses partly hidden by trees and shadows: outlines blur, some small ones are missed.",
}


def comparison_table() -> pd.DataFrame:
    """One table for Baseline 0, A and B on the test set, saved as results/comparison.csv."""
    names = {"baseline0": "Baseline 0: pixel difference", **RUNS}
    rows = [pd.read_csv(RESULTS / f"{run}_test.csv").assign(model=label) for run, label in names.items()]
    table = pd.concat(rows)[["model", "precision", "recall", "f1", "iou", "params_millions", "ms_per_tile", "device"]]
    table.to_csv(RESULTS / "comparison.csv", index=False, float_format="%.3f")
    return table


def plot_training_curves() -> None:
    """Training loss and validation F1 per epoch for A and B, side by side."""
    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(11, 4))
    for run, label in RUNS.items():
        log = pd.read_csv(RESULTS / f"{run}_train_log.csv")
        ax_loss.plot(log["epoch"], log["train_loss"], label=label)
        ax_f1.plot(log["epoch"], log["val_f1"], label=label)
    ax_loss.set(xlabel="epoch", ylabel="training loss (BCE + Dice)", title="Training loss")
    ax_f1.set(xlabel="epoch", ylabel="F1 (change class)", title="Validation F1", ylim=(0, 1))
    for ax in (ax_loss, ax_f1):
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(RESULTS / "training_curves.png", dpi=150)


def plot_examples(n: int = 4, seed: int = 0) -> None:
    """before | after | ground truth | A | B for n test tiles with a visible amount of change."""
    device = pick_device()
    models = {run: load_model(Path("checkpoints") / run, device)[0] for run in RUNS}
    names = list_pairs(DATA_ROOT, "test")
    candidates = [name for name in names if load_pair(DATA_ROOT, "test", name)[2].mean() > 0.02]
    chosen = np.random.default_rng(seed).choice(candidates, size=n, replace=False)

    titles = ["before", "after", "ground truth", *RUNS.values()]
    fig, axes = plt.subplots(n, 5, figsize=(15, 3.2 * n))
    for row, name in zip(axes, chosen):
        pre, post, mask = load_pair(DATA_ROOT, "test", name)
        preds = [predict_tile(m, pre, post, device) for m in models.values()]
        for ax, img, title in zip(row, [pre, post, mask, *preds], titles):
            ax.imshow(img, cmap="gray" if img.ndim == 2 else None)
            ax.set_title(f"{title} ({name})" if title == "before" else title, fontsize=9)
            ax.axis("off")
    fig.tight_layout()
    fig.savefig(RESULTS / "test_examples_a_vs_b.png", dpi=80)


def error_map(pred: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """RGB image: white = correctly found change, red = false alarm, blue = missed change."""
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    out[pred & (mask == 1)] = (255, 255, 255)
    out[pred & (mask == 0)] = (230, 40, 40)
    out[~pred & (mask == 1)] = (40, 120, 255)
    return out


def plot_failure_gallery(run: str = "model_b", n: int = 6) -> None:
    """The n test tiles with the most wrong pixels: before | after | errors, with a hypothesis each."""
    device = pick_device()
    model = load_model(Path("checkpoints") / run, device)[0]
    worst = pd.read_csv(RESULTS / f"{run}_per_tile.csv").head(n)
    fig, axes = plt.subplots(n, 3, figsize=(10, 3.6 * n))
    for row, tile in zip(axes, worst.itertuples()):
        pre, post, mask = load_pair(DATA_ROOT, "test", tile.tile)
        errors = error_map(predict_tile(model, pre, post, device), mask)
        for ax, img, title in zip(row, [pre, post, errors],
                                  [f"before ({tile.tile})", "after", f"errors: {tile.fp} FP / {tile.fn} FN px"]):
            ax.imshow(img)
            ax.set_title(title, fontsize=9)
            ax.set_xticks([])
            ax.set_yticks([])
        # The hypothesis goes under the middle image, centred on the row.
        row[1].set_xlabel(HYPOTHESES.get(tile.tile, ""), fontsize=9, style="italic")
    fig.suptitle("Worst 6 test tiles (white = found, red = false alarm, blue = missed)", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.985))  # leave room for the suptitle
    fig.savefig(RESULTS / "failure_gallery.png", dpi=80)


def plot_misalignment() -> None:
    """F1 vs. shift of the after image, for B, B + shift augmentation and Baseline 0 (headline figure)."""
    runs = {"model_b": "B: Siamese", "model_b_shiftaug": "B + shift augmentation", "baseline0": "Baseline 0"}
    sweeps = {label: pd.read_csv(RESULTS / f"{run}_shift_sweep.csv") for run, label in runs.items()
              if (RESULTS / f"{run}_shift_sweep.csv").exists()}
    fig, (ax_map, ax_after) = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for label, sweep in sweeps.items():
        ax_map.plot(sweep["shift_px"], sweep["f1"], marker="o", label=label)
        ax_after.plot(sweep["shift_px"], sweep["after_f1"], marker="o", label=label)
    ceiling = next(iter(sweeps.values()))
    ax_map.plot(ceiling["shift_px"], ceiling["ceiling_f1"], "k--", lw=1, label="perfect outline on shifted image")
    ax_map.set_title("Scored on the before image's map (mask stays put)", fontsize=10)
    ax_after.set_title("Scored on the after image (mask moves with it)", fontsize=10)
    for ax in (ax_map, ax_after):
        ax.set(xlabel="shift of the after image (pixels; 1 px = 0.5 m)", xticks=ceiling["shift_px"], ylim=(0, 1.02))
        ax.grid(alpha=0.3)
    ax_map.set_ylabel("F1 (change class)")
    ax_map.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RESULTS / "misalignment_f1.png", dpi=150)


if __name__ == "__main__":
    print(comparison_table().to_string(index=False))
    plot_training_curves()
    plot_examples()
    plot_failure_gallery()
    plot_misalignment()
