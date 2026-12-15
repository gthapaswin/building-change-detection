"""Simulated misregistration: move the after image by a few pixels."""
import numpy as np


def shift_image(image: np.ndarray, dx: int, dy: int) -> np.ndarray:
    """Move the image content dx pixels right and dy pixels down (negative = left/up).

    The strip that opens up at the edge is filled by mirroring the image (reflect
    padding), so there are no black borders for the model to latch onto.
    """
    h, w = image.shape[:2]
    pad = [(abs(dy), abs(dy)), (abs(dx), abs(dx))] + [(0, 0)] * (image.ndim - 2)
    padded = np.pad(image, pad, mode="reflect")
    top, left = abs(dy) - dy, abs(dx) - dx
    return padded[top:top + h, left:left + w]


def random_offset(k: float, rng: np.random.Generator) -> tuple[int, int]:
    """A shift of about k pixels in a random direction, rounded to whole pixels."""
    angle = rng.uniform(0, 2 * np.pi)
    return int(round(k * np.cos(angle))), int(round(k * np.sin(angle)))
