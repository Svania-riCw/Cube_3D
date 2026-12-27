#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Lightweight Deep Seam Compatibility Network (DeepSeamNet).

Given a concatenated seam window `[right strip of tile A | left strip of tile B]`
of shape `(B, 3, patch_h, 2 * strip_w)` (default 64x64), predicts the log-odds
that tile A's right border seamlessly continues into tile B's left border — even
across missing physical bezel gaps (up to 8px per side) and per-face lighting shifts.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision.models as models


class DeepSeamNet(nn.Module):
    def __init__(self, strip_w: int = 32, patch_h: int = 64, pretrained: bool = False):
        super().__init__()
        self.strip_w = strip_w
        self.patch_h = patch_h

        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        backbone = models.resnet18(weights=weights)
        # Keep stride=1 on conv1 so 64x64 seam crops retain crisp seam-boundary resolution
        backbone.conv1.stride = (1, 1)
        self.stem = nn.Sequential(backbone.conv1, backbone.bn1, backbone.relu, backbone.maxpool)
        self.layer1 = backbone.layer1
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3
        self.layer4 = backbone.layer4
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        # Also extract local seam-strip pooled features from layer2 (high-res along center seam)
        self.head = nn.Sequential(
            nn.Linear(512 + 128, 256),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = self.stem(x)
        f1 = self.layer1(f)
        f2 = self.layer2(f1)
        # Center columns of f2 sit directly on the tile-A | tile-B seam
        w2 = f2.shape[-1]
        c_mid = w2 // 2
        seam_feat = f2[:, :, :, max(0, c_mid - 2):min(w2, c_mid + 2)].mean(dim=(2, 3))
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        global_feat = self.pool(f4).flatten(1)
        return self.head(torch.cat([global_feat, seam_feat], dim=1))
