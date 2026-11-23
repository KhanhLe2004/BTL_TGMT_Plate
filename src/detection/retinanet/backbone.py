"""Backbone ResNet50-FPN cho RetinaNet (pretrained ImageNet).

Trích xuất 5 mức feature P3..P7 (stride 8→128, 256 channels) —
chuẩn kiến trúc FPN trong paper RetinaNet.
"""
from __future__ import annotations

from collections import OrderedDict

import torch
import torch.nn as nn
import torchvision.models as tv_models


class ResNet50FPN(nn.Module):
    """ResNet50 + FPN: trả về OrderedDict các mức P3, P4, P5, P6, P7."""

    def __init__(self, pretrained: bool = True, fpn_channels: int = 256) -> None:
        super().__init__()
        resnet = tv_models.resnet50(
            weights=tv_models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        )

        # 4 khối của ResNet50 (bỏ avgpool/fc)
        self.stem = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool
        )
        self.layer1 = resnet.layer1  # C2: 256ch, stride 4
        self.layer2 = resnet.layer2  # C3: 512ch, stride 8
        self.layer3 = resnet.layer3  # C4: 1024ch, stride 16
        self.layer4 = resnet.layer4  # C5: 2048ch, stride 32

        # Lateral connections C3..C5 → 256ch
        self.lat3 = nn.Conv2d(512, fpn_channels, 1)
        self.lat4 = nn.Conv2d(1024, fpn_channels, 1)
        self.lat5 = nn.Conv2d(2048, fpn_channels, 1)

        # Smooth conv sau khi cộng (giảm aliasing)
        self.smooth3 = nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1)
        self.smooth4 = nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1)
        self.smooth5 = nn.Conv2d(fpn_channels, fpn_channels, 3, padding=1)

        # P6, P7 từ C5 (stride 64, 128)
        self.p6 = nn.Conv2d(2048, fpn_channels, 3, stride=2, padding=1)
        self.p7 = nn.Sequential(
            nn.ReLU(inplace=True),
            nn.Conv2d(fpn_channels, fpn_channels, 3, stride=2, padding=1),
        )

        # Chỉ khởi tạo các lớp MỚI. Không đụng stem/layer1-4 vừa load ImageNet.
        new_layers = [
            self.lat3, self.lat4, self.lat5,
            self.smooth3, self.smooth4, self.smooth5,
            self.p6, self.p7,
        ]
        for root in new_layers:
            for m in root.modules():
                if isinstance(m, nn.Conv2d):
                    nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                    if m.bias is not None:
                        nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> OrderedDict[str, torch.Tensor]:
        c1 = self.stem(x)
        c2 = self.layer1(c1)
        c3 = self.layer2(c2)
        c4 = self.layer3(c3)
        c5 = self.layer4(c4)

        p5 = self.lat5(c5)
        p4 = self.lat4(c4) + nn.functional.interpolate(p5, scale_factor=2, mode="nearest")
        p3 = self.lat3(c3) + nn.functional.interpolate(p4, scale_factor=2, mode="nearest")

        p3, p4, p5 = self.smooth3(p3), self.smooth4(p4), self.smooth5(p5)
        p6 = self.p6(c5)
        p7 = self.p7(p6)

        return OrderedDict({"0": p3, "1": p4, "2": p5, "3": p6, "4": p7})
