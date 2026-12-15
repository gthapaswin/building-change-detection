"""Gradio demo: find buildings that were built or demolished between two satellite images.

Run from the repo root:  python app.py   (needs checkpoints/model_b/, see the README)
"""
import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent / "src"))
from evaluate import load_model, predict_tile  # noqa: E402

CHECKPOINT = Path("checkpoints/model_b")  # Siamese U-Net: best F1 on the original test set
EXAMPLES = Path("examples")
M2_PER_PIXEL = 0.25  # LEVIR-CD: 0.5 m x 0.5 m per pixel
DEVICE = torch.device("cpu")  # slow but runs anywhere
MODEL, _ = load_model(CHECKPOINT, DEVICE)


def pad_to_32(image: np.ndarray) -> np.ndarray:
    """Mirror-pad height and width up to a multiple of 32: the U-Net halves the size 5 times."""
    h, w = image.shape[:2]
    return np.pad(image, ((0, -h % 32), (0, -w % 32), (0, 0)), mode="reflect")


def detect_changes(before: np.ndarray, after: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[list]]:
    """Predict the change mask and return (overlay, side-by-side view, summary table)."""
    if before is None or after is None:
        raise gr.Error("Please provide both a before and an after image.")
    if before.shape != after.shape:
        raise gr.Error(f"The images must have the same size (got {before.shape[:2]} and {after.shape[:2]}).")
    h, w = before.shape[:2]
    mask = predict_tile(MODEL, pad_to_32(before), pad_to_32(after), DEVICE)[:h, :w]

    # Each connected group of change pixels counts as one changed building.
    n_components, _ = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    overlay = after.copy()
    overlay[mask] = (0.45 * overlay[mask] + 0.55 * np.array([255, 0, 0])).astype(np.uint8)
    gap = np.full((h, 12, 3), 255, dtype=np.uint8)
    side_by_side = np.concatenate([before, gap, after], axis=1)
    table = [["Changed buildings", f"{n_components - 1}"],
             ["Changed area", f"{mask.sum() * M2_PER_PIXEL:,.0f} m²"]]
    return overlay, side_by_side, table


def example_rows() -> list[list[str]]:
    """[before, after, ground truth] file paths for every bundled example."""
    tiles = sorted(p.name.removesuffix("_before.jpg") for p in EXAMPLES.glob("*_before.jpg"))
    return [[str(EXAMPLES / f"{t}_before.jpg"), str(EXAMPLES / f"{t}_after.jpg"), str(EXAMPLES / f"{t}_mask.png")]
            for t in tiles]


with gr.Blocks(title="Building change detection") as demo:
    gr.Markdown(
        "# Building change detection\n"
        "Upload a **before** and an **after** satellite image of the same area, or pick a bundled "
        "LEVIR-CD test example below. The model (Siamese U-Net, ResNet-34) marks buildings that were "
        "built or demolished in red.\n\n"
        "**Expects 0.5 m/pixel imagery** (like LEVIR-CD), with the two images roughly aligned. "
        "Runs on CPU, so a 1024×1024 pair takes a few seconds. Not for legal or enforcement "
        "decisions without human review."
    )
    with gr.Row():
        before = gr.Image(label="Before", type="numpy", image_mode="RGB")
        after = gr.Image(label="After", type="numpy", image_mode="RGB")
        truth = gr.Image(label="Ground truth (bundled examples only)", type="numpy", interactive=False)
    run = gr.Button("Detect changes", variant="primary")
    gr.Examples(example_rows(), inputs=[before, after, truth], label="Bundled test examples")
    overlay = gr.Image(label="After image with changes in red")
    side_by_side = gr.Image(label="Before | after")
    summary = gr.Dataframe(headers=["", "Value"], label="Summary")

    # A new upload has no ground truth, so clear the stale one.
    before.upload(lambda: None, outputs=truth)
    after.upload(lambda: None, outputs=truth)
    run.click(detect_changes, inputs=[before, after], outputs=[overlay, side_by_side, summary])


if __name__ == "__main__":
    demo.launch()
