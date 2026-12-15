"""Loss for binary change detection: weighted BCE + soft Dice."""
import torch
from torch import nn


class BCEDiceLoss(nn.Module):
    """BCE with pos_weight + soft Dice loss, summed.

    BCE gives a smooth per-pixel signal; pos_weight multiplies the loss on change pixels so
    that the rare class (~5% of pixels) is not ignored. Dice measures the overlap of the
    whole predicted change region with the true one, which is close to the F1 we report
    and does not care how many background pixels there are.
    """

    def __init__(self, pos_weight: float) -> None:
        """Store pos_weight as a buffer so .to(device) moves it with the module."""
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight]))

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """logits and target are (B,1,H,W); target holds 0/1 floats."""
        logits = logits.float()  # compute the loss in float32 even under mixed precision
        bce = self.bce(logits, target)
        probs = torch.sigmoid(logits)
        # Dice over the whole batch (not per crop): crops with no change then don't
        # produce a meaningless 0/0. The +1 keeps it defined when everything is empty.
        intersection = (probs * target).sum()
        dice = 1 - (2 * intersection + 1) / (probs.sum() + target.sum() + 1)
        return bce + dice
