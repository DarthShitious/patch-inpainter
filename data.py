from pathlib import Path
import random

import torch
from torch.utils.data import Dataset
from torchvision.io import read_image
from torchvision.transforms import Resize


class ImageDataset(Dataset):
    """Dataset that returns:
       - filled: resized image with a random noisy patch
       - target_full: resized clean image
       - patch_coords: (top, left) of the patch in resized coordinates
    """

    def __init__(
        self,
        root,
        dataset_size: int,
        input_size: tuple,
        fill_size: tuple,
        extensions=(".png", ".jpg", ".jpeg"),
    ):
        self.root = Path(root)
        self.input_size = input_size          # (H, W) for resized image
        self.fill_size = fill_size            # (patch_h, patch_w)
        self.extensions = tuple(e.lower() for e in extensions)
        self.dataset_size = int(dataset_size)

        # Collect all image paths under root
        self.samples = [
            p for p in self.root.rglob("*") if p.suffix.lower() in self.extensions
        ]
        if len(self.samples) > self.dataset_size:
            random.shuffle(self.samples)
            self.samples = self.samples[: self.dataset_size]

        # Resize transform to desired input_size
        self.input_transform = Resize(self.input_size)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path = self.samples[idx]

        # Read and normalize to [0, 1] float
        img = read_image(str(path)).float() / 255.0  # Tensor[C, H, W] in [0, 1]

        # Resize to input_size
        img = self.input_transform(img)  # [C, H, W] -> [C, input_h, input_w]
        target_full = img  # clean full image

        c, h, w = img.shape
        patch_h, patch_w = map(int, self.fill_size)

        patch_h = min(patch_h, h)
        patch_w = min(patch_w, w)

        # Choose patch location in resized coordinates
        top = random.randint(0, h - patch_h) if h > patch_h else 0
        left = random.randint(0, w - patch_w) if w > patch_w else 0

        # Build noisy version
        filled = img.clone()
        noise = torch.rand((c, patch_h, patch_w), dtype=img.dtype, device=img.device)
        filled[:, top : top + patch_h, left : left + patch_w] = noise

        patch_coords = torch.tensor([top, left], dtype=torch.long)  # (2,)

        # Return:
        #  - full noisy image
        #  - full clean target
        #  - patch coords for loss & reconstruction
        return filled, target_full, patch_coords
