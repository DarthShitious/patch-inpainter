import torch
from torch import nn
from torchvision import models


class DumbAssImageFiller(nn.Module):
    """
    Takes a full image [B, 3, H, W] and predicts only the patch contents
    [B, 3, patch_h, patch_w] corresponding to the noised patch.
    """

    def __init__(self, input_shape=(3, 64, 64), patch_size=(8, 8)):
        super(DumbAssImageFiller, self).__init__()
        self.input_shape = input_shape
        self.patch_size = patch_size

        c, h, w = self.input_shape
        patch_h, patch_w = self.patch_size

        self._flat_in = c * h * w
        self._flat_out = c * patch_h * patch_w

        hidden_size = max(128, self._flat_in // 8)

        self.mlp = nn.Sequential(
            nn.Linear(self._flat_in, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, self._flat_out),
        )

    def forward(self, input):
        # input expected shape: [B, C, H, W] matching self.input_shape
        batch_size = input.shape[0]
        x = input.reshape(batch_size, self._flat_in)
        x = self.mlp(x)
        c, ph, pw = self.input_shape[0], self.patch_size[0], self.patch_size[1]
        x = x.reshape(batch_size, c, ph, pw)
        return x


class ResNetImageFiller(nn.Module):
    """
    ResNet18 backbone + MLP head predicting only the patch [B, 3, patch_h, patch_w].
    """

    def __init__(
        self,
        input_shape=(3, 64, 64),
        patch_size=(8, 8),
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ):
        super(ResNetImageFiller, self).__init__()
        self.input_shape = input_shape
        self.patch_size = patch_size

        c, h, w = self.input_shape
        patch_h, patch_w = self.patch_size

        self._flat_out = c * patch_h * patch_w

        # Load a resnet18 backbone
        if pretrained:
            try:
                weights = models.ResNet18_Weights.IMAGENET1K_V1
            except AttributeError:
                weights = "IMAGENET1K_V1"
        else:
            weights = None

        backbone = models.resnet18(weights=weights)

        # Feature extractor: everything up to (and including) avgpool
        self.backbone = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
            backbone.avgpool,  # [B, 512, 1, 1]
        )

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        feat_dim = backbone.fc.in_features  # 512 for resnet18

        # Small MLP head that maps feature vector -> flattened patch
        hidden_dim = max(512, self._flat_out // 2)
        self.head = nn.Sequential(
            nn.Flatten(),  # [B, 512, 1, 1] -> [B, 512]
            nn.Linear(feat_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, self._flat_out),
        )

    def forward(self, x):
        # x: [B, 3, H, W]
        feats = self.backbone(x)  # [B, 512, 1, 1]
        out = self.head(feats)    # [B, flat_out]
        c = self.input_shape[0]
        ph, pw = self.patch_size
        out = out.reshape(-1, c, ph, pw)  # [B, 3, patch_h, patch_w]
        return out


class ResNetConvImageFiller(nn.Module):
    """
    ResNet18 backbone + small conv-transpose head (patch) + location head.

    Input:  [B, 3, 64, 64]  (noisy image in [0,1])
    Internally:
        -> resize to 224x224
        -> ImageNet normalize
        -> resnet18 backbone -> [B, 512, 7, 7]
        -> shared features feed:
             - patch head via pooled 2x2 conv stack -> [B, 3, ph, pw]
             - loc head via global pool + MLP -> [B, 2] in [0,1]

    Forward returns:
        patch_pred, center_pred
    """

    def __init__(
        self,
        input_shape=(3, 64, 64),
        patch_size=(8, 8),
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ):
        super(ResNetConvImageFiller, self).__init__()
        self.input_shape = input_shape
        self.patch_size = patch_size

        c, h, w = self.input_shape
        patch_h, patch_w = self.patch_size

        if patch_h != 8 or patch_w != 8:
            raise ValueError(
                "ResNetConvImageFiller currently assumes patch_size=(8, 8)"
            )

        # -----------------------------------------
        # Proper ImageNet preprocessing
        # -----------------------------------------
        self.register_buffer(
            "imagenet_mean",
            torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1),
        )
        self.register_buffer(
            "imagenet_std",
            torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1),
        )

        self.input_resize = nn.Upsample(
            size=(224, 224), mode="bilinear", align_corners=False
        )

        # -----------------------------------------
        # Load ResNet
        # -----------------------------------------
        if pretrained:
            try:
                weights = models.ResNet18_Weights.IMAGENET1K_V1
            except AttributeError:
                weights = "IMAGENET1K_V1"
        else:
            weights = None

        backbone = models.resnet18(weights=weights)

        # Backbone without avgpool & fc
        self.backbone = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
            backbone.layer1,
            backbone.layer2,
            backbone.layer3,
            backbone.layer4,
        )
        # Output shape: [B, 512, 7, 7] for 224x224 input

        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad = False

        # Shared pool for patch head
        self.spatial_pool = nn.AdaptiveAvgPool2d((2, 2))

        # -----------------------------------------
        # Patch head: 2x2 → 4x4 → 8x8
        # -----------------------------------------
        self.patch_head = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(256, c, kernel_size=4, stride=2, padding=1),
        )

        # -----------------------------------------
        # Location head: global pooled features -> (y, x) in [0,1]
        # -----------------------------------------
        self.loc_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.loc_head = nn.Sequential(
            nn.Flatten(),          # [B, 512, 1, 1] -> [B, 512]
            nn.Linear(512, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, 2),
            nn.Sigmoid(),          # normalized (y, x) in [0, 1]
        )

    def forward(self, x):
        """
        x: [B, 3, 64, 64] in [0, 1]
        Returns:
            patch_pred:   [B, 3, 8, 8]
            center_pred:  [B, 2] in [0,1]
        """

        # -------------------------------
        # Proper ResNet preprocessing
        # -------------------------------
        x = self.input_resize(x)                 # [B, 3, 224, 224]
        x = (x - self.imagenet_mean) / self.imagenet_std

        # -------------------------------
        # Backbone features
        # -------------------------------
        feats = self.backbone(x)                 # [B, 512, 7, 7]

        # Patch head path
        feats_patch = self.spatial_pool(feats)   # [B, 512, 2, 2]
        patch_out = self.patch_head(feats_patch) # [B, 3, 8, 8]

        # Location head path
        feats_loc = self.loc_pool(feats)         # [B, 512, 1, 1]
        center_out = self.loc_head(feats_loc)    # [B, 2] in [0,1]

        return patch_out, center_out


class PatchCenterRegressor(nn.Module):
    """
    Original standalone patch center regressor (unused in main.py now,
    but kept around in case you want to experiment with it separately).
    """

    def __init__(self, input_shape=(3, 64, 64)):
        super(PatchCenterRegressor, self).__init__()
        c, h, w = input_shape

        self.features = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=3, stride=2, padding=1),  # 32x32
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),  # 16x16
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),  # 8x8
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),  # [B, 128, 1, 1]
        )

        self.head = nn.Sequential(
            nn.Flatten(),          # [B, 128]
            nn.Linear(128, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, 2),
            nn.Sigmoid(),          # normalized (y, x) in [0, 1]
        )

    def forward(self, x):
        x = self.features(x)
        x = self.head(x)
        return x
