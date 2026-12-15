"""LEVIR-CD dataset: loads (before, after, mask) triplets and applies paired augmentations."""
import os
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")  # skip albumentations' online version check

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from shift import random_offset, shift_image

# The ResNet-34 encoder was pretrained on ImageNet images normalised with these values,
# so our inputs must be normalised the same way.
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def list_pairs(root: str | Path, split: str) -> list[str]:
    """Return the sorted tile filenames of a split (the same name is used in A/, B/ and label/)."""
    return sorted(p.name for p in (Path(root) / split / "A").glob("*.png"))


def load_pair(root: str | Path, split: str, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load one tile as (before RGB uint8, after RGB uint8, mask uint8 with values {0, 1})."""
    folder = Path(root) / split
    pre = cv2.cvtColor(cv2.imread(str(folder / "A" / name)), cv2.COLOR_BGR2RGB)
    post = cv2.cvtColor(cv2.imread(str(folder / "B" / name)), cv2.COLOR_BGR2RGB)
    mask = cv2.imread(str(folder / "label" / name), cv2.IMREAD_GRAYSCALE)
    # Masks are 0/255, but a few pixels are 156 or 254 (anti-aliasing leftovers): count them as change.
    return pre, post, (mask > 127).astype(np.uint8)


def to_tensor(image: np.ndarray) -> torch.Tensor:
    """Turn an HxWx3 uint8 RGB image into a 3xHxW ImageNet-normalised float tensor."""
    x = (image.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(x.transpose(2, 0, 1).copy())


class LevirCDDataset(Dataset):
    """Returns (pre, post, mask) tensors: 3xHxW, 3xHxW and 1xHxW (float 0/1).

    With augment=False (val/test) the full 1024x1024 tile is returned unchanged.
    """

    def __init__(self, root: str | Path, split: str, crop_size: int = 512, augment: bool = False,
                 max_shift: int = 0) -> None:
        """Index the tiles of one split and set up the augmentations.

        max_shift > 0 turns on misregistration-aware augmentation (Phase 4): the after
        image is moved by a random 0..max_shift pixels in a random direction.
        """
        self.max_shift = max_shift
        self.root = root
        self.split = split
        self.names = list_pairs(root, split)
        self.augment = augment
        # Geometric transforms must move before, after and mask in exactly the same way,
        # or the pixels would stop lining up. additional_targets tells albumentations to
        # reuse the same random crop/flip/rotation for "post" as for "image".
        self.geometric = A.Compose(
            [
                A.RandomCrop(crop_size, crop_size),
                A.HorizontalFlip(p=0.5),
                A.VerticalFlip(p=0.5),
                A.RandomRotate90(p=0.5),
            ],
            additional_targets={"post": "image"},
        )
        # Lighting is changed independently for before and after: real pairs are taken
        # on different days, and the model must not call a brightness change a "new building".
        self.photometric = A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5)

    def __len__(self) -> int:
        """Number of tiles in the split."""
        return len(self.names)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load tile idx, augment it if training, and convert it to tensors."""
        pre, post, mask = load_pair(self.root, self.split, self.names[idx])
        if self.augment:
            out = self.geometric(image=pre, post=post, mask=mask)
            pre, post, mask = out["image"], out["post"], out["mask"]
            pre = self.photometric(image=pre)["image"]
            post = self.photometric(image=post)["image"]
            if self.max_shift > 0:
                # Only "post" moves; the mask stays put, so the model must learn to find
                # changes even when the two dates don't line up exactly.
                # np.random (seeded per DataLoader worker in train.py) keeps runs repeatable.
                dx, dy = random_offset(np.random.uniform(0, self.max_shift), np.random)
                post = shift_image(post, dx, dy)
        mask_t = torch.from_numpy(mask.astype(np.float32)).unsqueeze(0)
        return to_tensor(pre), to_tensor(post), mask_t
