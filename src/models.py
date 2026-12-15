"""Change-detection models. Every model takes (pre, post) and returns 1-channel change logits."""
import segmentation_models_pytorch as smp
import torch
from torch import nn


class EarlyFusionUNet(nn.Module):
    """Model A: stack before and after as one 6-channel image and run a normal U-Net.

    smp adapts the ImageNet ResNet-34 to 6 input channels by copying the pretrained RGB
    filters to channels 0-2 (before) and 3-5 (after) and scaling all of them by 3/6, so the
    first layer's output starts at the same scale as with a normal 3-channel image.
    """

    def __init__(self, pretrained: bool = True) -> None:
        """Build the U-Net with a ResNet-34 encoder."""
        super().__init__()
        self.unet = smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet" if pretrained else None,
            in_channels=6,
            classes=1,
        )

    def forward(self, pre: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        """(B,3,H,W) before + (B,3,H,W) after -> (B,1,H,W) change logits."""
        return self.unet(torch.cat([pre, post], dim=1))


class SiameseUNet(nn.Module):
    """Model B: one shared ResNet-34 encoder looks at before and after separately.

    At every encoder level the two feature maps are fused as
    concat[f_pre, f_post, |f_pre - f_post|] -> 1x1 conv (back to the original channel
    count), and the fused maps go into one standard U-Net decoder as skip connections.
    """

    def __init__(self, pretrained: bool = True) -> None:
        """Borrow the encoder, decoder and head of a normal 3-channel smp U-Net."""
        super().__init__()
        unet = smp.Unet(
            encoder_name="resnet34",
            encoder_weights="imagenet" if pretrained else None,
            in_channels=3,
            classes=1,
        )
        self.encoder = unet.encoder
        self.decoder = unet.decoder
        self.head = unet.segmentation_head
        # encoder.out_channels = (3, 64, 64, 128, 256, 512). Level 0 is the input image
        # itself and smp's decoder ignores it, so only levels 1-5 get a fusion conv.
        channels = self.encoder.out_channels[1:]
        self.fuse = nn.ModuleList([nn.Conv2d(3 * c, c, kernel_size=1) for c in channels])

    def forward(self, pre: torch.Tensor, post: torch.Tensor) -> torch.Tensor:
        """(B,3,H,W) before + (B,3,H,W) after -> (B,1,H,W) change logits."""
        # Same weights for both images, so the same building gives the same features
        # in both dates and only real changes make the features differ.
        f_pre = self.encoder(pre)
        f_post = self.encoder(post)
        fused = [f_pre[0]]  # placeholder for level 0, which the decoder drops
        for conv, a, b in zip(self.fuse, f_pre[1:], f_post[1:]):
            # |a - b| hands the decoder "what changed" directly instead of making it learn subtraction.
            fused.append(conv(torch.cat([a, b, torch.abs(a - b)], dim=1)))
        return self.head(self.decoder(*fused))


def build_model(name: str, pretrained: bool = True) -> nn.Module:
    """Create a model by its CLI name."""
    if name == "early":
        return EarlyFusionUNet(pretrained)
    if name == "siamese":
        return SiameseUNet(pretrained)
    raise ValueError(f"unknown model: {name}")


def count_parameters(model: nn.Module) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
