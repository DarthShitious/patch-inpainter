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
    batch_size = 64
    epochs = 1000
    train_steps = 512
    test_steps = 128
    train_dir = Path("/home/tabbott/human-and-non-human/training_set/training_set/humans/")
    test_dir = Path("/home/tabbott/human-and-non-human/test_set/test_set/humans/")
    learning_rate = 5e-4

    # ----- Model -----
    # Choose whichever you want by uncommenting:
    # model = DumbAssImageFiller(
    #     input_shape=tuple((3, *input_size)),
    #     patch_size=fill_size,
    # ).to(device)

    # model = ResNetImageFiller(
    #     input_shape=tuple((3, *input_size)),
    #     patch_size=fill_size,
    #     pretrained=True,
    #     freeze_backbone=False,
    # ).to(device)

    model = ResNetConvImageFiller(
        input_shape=tuple((3, *input_size)),
        patch_size=fill_size,
        pretrained=True,
        freeze_backbone=False,
    ).to(device)

    # Optimizer
    optimizer = AdamW(
        params=model.parameters(),
        lr=learning_rate,
    )

    # Print number of model parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")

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

    patch_h, patch_w = fill_size

    # ----- Train this mofo -----
    for ep in range(epochs):

        # ========= Train =========
        model.train()
        loss_sum = 0.0
        batch_count = 0

        for step, sample in enumerate(train_loader):
            # sample: (filled, target_full, patch_coords)
            input_images, target_full, patch_coords = sample
            input_images = input_images.to(device)      # [B, 3, H, W]
            target_full = target_full.to(device)        # [B, 3, H, W]
            patch_coords = patch_coords.to(device)      # [B, 2] -> (top, left)

            optimizer.zero_grad()

            # Predict patch
            pred_patches = model(input_images)          # [B, 3, ph, pw]

            # Gather GT patches
            gt_patches = torch.empty_like(pred_patches)
            for i in range(input_images.size(0)):
                top = int(patch_coords[i, 0].item())
                left = int(patch_coords[i, 1].item())
                gt_patches[i] = target_full[i, :, top:top + patch_h, left:left + patch_w]

            loss = torch.mean((gt_patches - pred_patches) ** 2)

            loss.backward()
            optimizer.step()

            loss_sum += loss.item()
            batch_count += 1

        # epoch average
        if batch_count:
            loss_avg_train = loss_sum / batch_count
            print(f"Epoch {ep+1} - Avg Train Loss: {loss_avg_train:0.6f}")

        # ========= Test =========
        model.eval()
        test_loss_sum = 0.0
        test_batch_count = 0
        last_inp = last_tgt_full = last_coords = last_pred_patches = None

        with torch.no_grad():
            for step, sample in enumerate(test_loader):
                inp, tgt_full, coords = sample
                inp = inp.to(device)             # [B, 3, H, W]
                tgt_full = tgt_full.to(device)   # [B, 3, H, W]
                coords = coords.to(device)       # [B, 2]

                pred_patches = model(inp)        # [B, 3, ph, pw]

                # GT patches
                gt_patches = torch.empty_like(pred_patches)
                for i in range(inp.size(0)):
                    top = int(coords[i, 0].item())
                    left = int(coords[i, 1].item())
                    gt_patches[i] = tgt_full[i, :, top:top + patch_h, left:left + patch_w]

                loss = torch.mean((gt_patches - pred_patches) ** 2)
                test_loss_sum += loss.item()
                test_batch_count += 1

                # keep CPU copy of the last test batch for visualization
                last_inp = inp.cpu()
                last_tgt_full = tgt_full.cpu()
                last_coords = coords.cpu()
                last_pred_patches = pred_patches.cpu()

        if test_batch_count:
            loss_avg_test = test_loss_sum / test_batch_count
            print(f"Epoch {ep+1} - Avg Test Loss: {loss_avg_test:0.6f}")

        # ========= Eval images =========
        # Every 10 epochs save 3xN grid:
        #   Row 1: noisy input
        #   Row 2: full clean target
        #   Row 3: full image with predicted patch inserted
        if (ep + 1) % 1 == 0:
            if test_batch_count == 0 or last_inp is None:
                print("No test images available to save for evaluation.")
            else:
                epoch = ep + 1
                script_dir = Path(__file__).resolve().parent
                save_dir = script_dir / "eval_images"
                save_dir.mkdir(parents=True, exist_ok=True)

                n_cols = 4
                n = min(n_cols, last_inp.size(0))  # up to 4 images

                inp_vis = last_inp[:n]          # [n, 3, H, W]
                tgt_vis = last_tgt_full[:n]     # [n, 3, H, W]
                coords_vis = last_coords[:n]    # [n, 2]
                pred_patch_vis = last_pred_patches[:n]  # [n, 3, ph, pw]

                # Build full predicted images by replacing only the patch region
                pred_full_vis = inp_vis.clone()  # start from noisy input
                for i in range(n):
                    top = int(coords_vis[i, 0].item())
                    left = int(coords_vis[i, 1].item())
                    pred_full_vis[i, :, top:top + patch_h, left:left + patch_w] = pred_patch_vis[i]

                # Stack for 3-row grid: [inputs..., targets..., preds...]
                stacked = torch.cat([inp_vis, tgt_vis, pred_full_vis], dim=0)

                grid = vutils.make_grid(
                    stacked,
                    nrow=n,
                    padding=2,
                    normalize=True,
                    scale_each=True,
                )

                print("Saving eval images!")
                vutils.save_image(grid, save_dir / f"eval_{epoch:04d}.png")
