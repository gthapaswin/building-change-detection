"""Checks the misalignment shift on small hand-made images."""
import numpy as np

from shift import random_offset, shift_image


def test_zero_shift_is_identity() -> None:
    """Shifting by (0, 0) must return the image unchanged."""
    img = np.arange(25).reshape(5, 5)
    assert np.array_equal(shift_image(img, 0, 0), img)


def test_content_moves_right_and_down() -> None:
    """A single bright pixel at (row 1, col 1) ends up at (row 2, col 3) after dx=2, dy=1."""
    img = np.zeros((6, 6), dtype=np.uint8)
    img[1, 1] = 255
    out = shift_image(img, dx=2, dy=1)
    assert out.shape == img.shape
    assert out[2, 3] == 255
    assert out[1, 1] == 0


def test_edges_are_mirrored_and_colour_kept() -> None:
    """Shifting left by 1 fills the new last column by reflection; RGB channels are untouched."""
    img = np.stack([np.tile(np.arange(4), (4, 1))] * 3, axis=-1)  # columns 0 1 2 3
    out = shift_image(img, dx=-1, dy=0)
    assert out.shape == (4, 4, 3)
    assert out[0, :, 0].tolist() == [1, 2, 3, 2]  # reflect padding mirrors column 2


def test_random_offset_has_roughly_length_k() -> None:
    """Whatever the direction, the shift length stays within rounding of k."""
    rng = np.random.default_rng(0)
    for _ in range(100):
        dx, dy = random_offset(8, rng)
        assert abs(np.hypot(dx, dy) - 8) <= 1
