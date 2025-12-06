import os
from pathlib import Path
import random

import numpy as np
import torch
from torch.optim.adamw import AdamW
from torch.utils.data import DataLoader
import torchvision.utils as vutils

from model import (
    DumbAssImageFiller,
    ResNetImageFiller,
    ResNetConvImageFiller,
)
from data import ImageDataset


def draw_cross(img: torch.Tensor, cy: float, cx: float, color: torch.Tensor, size: int = 2):
    """
    Draw a simple cross on img at (cy, cx) with given color.
    img: [3, H, W], color: [3] in [0,1]
    """
    _, H, W = img.shape
    cy = int(round(cy))
    cx = int(round(cx))
    if not (0 <= cy < H and 0 <= cx < W):
        return

    # Vertical line
    for dy in range(-size, size + 1):
        y = cy + dy
        if 0 <= y < H:
            img[:, y, cx] = color

    # Horizontal line
    for dx in range(-size, size + 1):
        x = cx + dx
        if 0 <= x < W:
            img[:, cy, x] = color


if __name__ == "__main__":

    # Reproducibility
    torch.manual_seed(0)
    random.seed(0)
    np.random.seed(0)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(0)

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    input_size = (64, 64)
    fill_size = (8, 8)  # patch size
    patch_h, patch_w = fill_size

    batch_size = 64
    epochs = 1000
    train_steps = 512
    test_steps = 128
    train_dir = Path("/home/tabbott/human-and-non-human/training_set/training_set/humans/")
    test_dir = Path("/home/tabbott/human-and-non-human/test_set/test_set/humans/")
    learning_rate = 5e-4
    loc_loss_weight = 0.5  # weight for location auxiliary loss

    # ----- Model -----
    # In-painting / patch-prediction model with shared location head
    model = ResNetConvImageFiller(
        input_shape=tuple((3, *input_size)),
        patch_size=fill_size,
        pretrained=True,
        freeze_backbone=False,
    ).to(device)

    # If you ever want to use the other models, you'd need a separate locator
    # or remove the location loss. For now we focus on ResNetConvImageFiller.

    # Optimizer (over dual-head model)
    optimizer = AdamW(
        params=model.parameters(),
        lr=learning_rate,
    )

    # Print number of model parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters (filler + locator heads): {total_params:,}")

    # ----- Datasets -----
    train_dataset = ImageDataset(
        input_size=input_size,
        fill_size=fill_size,
        root=train_dir,
        dataset_size=train_steps * batch_size,  # max number of images used
    )

    test_dataset = ImageDataset(
        input_size=input_size,
        fill_size=fill_size,
        root=test_dir,
        dataset_size=test_steps * batch_size,
    )

    train_loader = DataLoader(
        dataset=train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
    )

    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    # ----- Train this mofo -----
    for ep in range(epochs):

        # ========= Train =========
        model.train()
        loss_sum = 0.0
        patch_loss_sum = 0.0
        loc_loss_sum = 0.0
        batch_count = 0

        for step, sample in enumerate(train_loader):
            # sample: (noisy_full, target_full, patch_coords)
            noisy_full, target_full, patch_coords = sample
            noisy_full = noisy_full.to(device)       # [B, 3, H, W]
            target_full = target_full.to(device)     # [B, 3, H, W]
            patch_coords = patch_coords.to(device)   # [B, 2] -> (top, left)

            B, C, H, W = noisy_full.shape

            optimizer.zero_grad()

            # Predict patch and center (shared backbone)
            pred_patches, pred_centers = model(noisy_full)
            # pred_patches: [B, 3, ph, pw]
            # pred_centers: [B, 2] in [0,1]

            # Gather GT patches and build reconstructed full images
            gt_patches = torch.empty_like(pred_patches)
            recon_full = noisy_full.clone()

            # Normalized center targets [B, 2] (y, x) in [0,1]
            centers = torch.empty((B, 2), device=device, dtype=torch.float32)

            for i in range(B):
                top = int(patch_coords[i, 0].item())
                left = int(patch_coords[i, 1].item())
                gt_patches[i] = target_full[i, :, top:top + patch_h, left:left + patch_w]

                # splice predicted patch into noisy image
                recon_full[i, :, top:top + patch_h, left:left + patch_w] = pred_patches[i]

                # center in pixels
                cy = top + patch_h / 2.0
                cx = left + patch_w / 2.0
                centers[i, 0] = cy / float(H)  # normalized y
                centers[i, 1] = cx / float(W)  # normalized x

            # Patch reconstruction loss
            patch_loss = torch.mean((gt_patches - pred_patches) ** 2)

            # Location regression loss
            loc_loss = torch.mean((pred_centers - centers) ** 2)

            loss = patch_loss + loc_loss_weight * loc_loss

            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            patch_loss_sum += patch_loss.item()
            loc_loss_sum += loc_loss.item()
            batch_count += 1

        # epoch average
        if batch_count:
            loss_avg_train = loss_sum / batch_count
            patch_loss_avg_train = patch_loss_sum / batch_count
            loc_loss_avg_train = loc_loss_sum / batch_count
            print(
                f"Epoch {ep+1} - "
                f"Train Total: {loss_avg_train:0.6f} "
                f"(Patch: {patch_loss_avg_train:0.6f}, Loc: {loc_loss_avg_train:0.6f})"
            )

        # ========= Test =========
        model.eval()
        test_loss_sum = 0.0
        test_patch_loss_sum = 0.0
        test_loc_loss_sum = 0.0
        test_batch_count = 0

        last_noisy = last_tgt_full = last_coords = None
        last_pred_patches = last_recon_full = last_pred_centers = None

        with torch.no_grad():
            for step, sample in enumerate(test_loader):
                noisy_full, tgt_full, coords = sample
                noisy_full = noisy_full.to(device)     # [B, 3, H, W]
                tgt_full = tgt_full.to(device)         # [B, 3, H, W]
                coords = coords.to(device)             # [B, 2]

                B, C, H, W = noisy_full.shape

                pred_patches, pred_centers = model(noisy_full)

                gt_patches = torch.empty_like(pred_patches)
                recon_full = noisy_full.clone()
                centers = torch.empty((B, 2), device=device, dtype=torch.float32)

                for i in range(B):
                    top = int(coords[i, 0].item())
                    left = int(coords[i, 1].item())
                    gt_patches[i] = tgt_full[i, :, top:top + patch_h, left:left + patch_w]
                    recon_full[i, :, top:top + patch_h, left:left + patch_w] = pred_patches[i]

                    cy = top + patch_h / 2.0
                    cx = left + patch_w / 2.0
                    centers[i, 0] = cy / float(H)
                    centers[i, 1] = cx / float(W)

                patch_loss = torch.mean((gt_patches - pred_patches) ** 2)
                loc_loss = torch.mean((pred_centers - centers) ** 2)
                loss = patch_loss + loc_loss_weight * loc_loss

                test_loss_sum += loss.item()
                test_patch_loss_sum += patch_loss.item()
                test_loc_loss_sum += loc_loss.item()
                test_batch_count += 1

                # keep CPU copy of the last test batch for visualization
                last_noisy = noisy_full.cpu()
                last_tgt_full = tgt_full.cpu()
                last_coords = coords.cpu()
                last_pred_patches = pred_patches.cpu()
                last_recon_full = recon_full.cpu()
                last_pred_centers = pred_centers.cpu()

        if test_batch_count:
            loss_avg_test = test_loss_sum / test_batch_count
            patch_loss_avg_test = test_patch_loss_sum / test_batch_count
            loc_loss_avg_test = test_loc_loss_sum / test_batch_count
            print(
                f"Epoch {ep+1} - "
                f"Test Total: {loss_avg_test:0.6f} "
                f"(Patch: {patch_loss_avg_test:0.6f}, Loc: {loc_loss_avg_test:0.6f})"
            )

        # ========= Eval images =========
        # Every epoch (for now) save 3xN grid:
        #   Row 1: noisy input (with predicted center cross)
        #   Row 2: full clean target
        #   Row 3: reconstructed image
        if (ep + 1) % 1 == 0:
            if test_batch_count == 0 or last_noisy is None:
                print("No test images available to save for evaluation.")
            else:
                epoch = ep + 1
                script_dir = Path(__file__).resolve().parent
                save_dir = script_dir / "eval_images"
                save_dir.mkdir(parents=True, exist_ok=True)

                n_cols = 4
                n = min(n_cols, last_noisy.size(0))  # up to 4 images

                noisy_vis = last_noisy[:n]           # [n, 3, H, W]
                tgt_vis = last_tgt_full[:n]          # [n, 3, H, W]
                recon_full_vis = last_recon_full[:n]        # [n, 3, H, W]
                pred_centers_vis = last_pred_centers[:n]    # [n, 2] in [0,1]

                _, _, H, W = noisy_vis.shape

                green = torch.tensor([0.0, 1.0, 0.0])

                # Annotate ONLY predicted centers on the noisy images
                for i in range(n):
                    # Predicted center in pixel coords
                    cy_pred = float(pred_centers_vis[i, 0].item()) * H
                    cx_pred = float(pred_centers_vis[i, 1].item()) * W

                    cy_pred = max(0, min(H - 1, cy_pred))
                    cx_pred = max(0, min(W - 1, cx_pred))

                    draw_cross(noisy_vis[i], cy_pred, cx_pred, green)

                # Stack for 3-row grid: [noisy..., targets..., preds...]
                stacked = torch.cat([noisy_vis, tgt_vis, recon_full_vis], dim=0)

                grid = vutils.make_grid(
                    stacked,
                    nrow=n,
                    padding=2,
                    normalize=True,
                    scale_each=True,
                )

                print("Saving eval images!")
                vutils.save_image(grid, save_dir / f"eval_{epoch:04d}.png")
