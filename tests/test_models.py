"""One forward pass per model: the output must be a 1-channel map the size of the input."""
import pytest
import torch

from models import build_model


@pytest.mark.parametrize("name", ["early", "siamese"])
def test_forward_shape(name: str) -> None:
    """Random weights (no download) and a small 64x64 input keep the test fast."""
    model = build_model(name, pretrained=False).eval()
    pre, post = torch.randn(2, 3, 64, 64), torch.randn(2, 3, 64, 64)
    with torch.no_grad():
        out = model(pre, post)
    assert out.shape == (2, 1, 64, 64)
