"""Anchor generator cho RetinaNet (chuẩn paper: sizes × ratios × scales)."""
from __future__ import annotations

import torch
from torch import Tensor


class AnchorGenerator:
    """Sinh anchor trên 5 mức FPN P3..P7.

    sizes  = [32, 64, 128, 256, 512]  (mỗi level)
    ratios = [0.5, 1.0, 1.5, 2.5]     (2.5 tối ưu cho biển số dài)
    scales = [1.0, 1.259, 1.587]      (2^0, 2^(1/3), 2^(2/3))
    → 4×3 = 12 anchor mỗi vị trí mỗi level.
    """

    def __init__(
        self,
        sizes: list[int] | None = None,
        aspect_ratios: list[float] | None = None,
        scales: list[float] | None = None,
    ) -> None:
        self.sizes = sizes or [32, 64, 128, 256, 512]
        self.aspect_ratios = aspect_ratios or [0.5, 1.0, 1.5, 2.5]
        self.scales = scales or [1.0, 1.259, 1.587]
        self.num_anchors_per_loc = len(self.aspect_ratios) * len(self.scales)

        self.cell_anchors = [self._gen_cell_anchors(s) for s in self.sizes]

    def _gen_cell_anchors(self, base_size: int) -> Tensor:
        """Sinh anchor tại 1 vị trí (tâm 0,0) cho 1 level: (num_anchors, 4) xyxy."""
        anchors = []
        for ratio in self.aspect_ratios:
            # w*h = (base*scale)^2 ; w/h = ratio
            for scale in self.scales:
                area = (base_size * scale) ** 2
                w = (area * ratio) ** 0.5
                h = area / w
                anchors.append([-w / 2, -h / 2, w / 2, h / 2])
        return torch.tensor(anchors, dtype=torch.float32)

    def grid_anchors(self, feat_maps: list[tuple[int, int]], strides: list[int]) -> list[Tensor]:
        """Sinh toàn bộ anchor của 1 ảnh cho từng level: (H*W*num_anchors, 4)."""
        anchors_per_level = []
        for (h, w), stride, cell in zip(feat_maps, strides, self.cell_anchors):
            shift_x = torch.arange(0, w, dtype=torch.float32) * stride
            shift_y = torch.arange(0, h, dtype=torch.float32) * stride
            sy, sx = torch.meshgrid(shift_y, shift_x, indexing="ij")
            shifts = torch.stack([sx.reshape(-1), sy.reshape(-1)] * 2, dim=1)  # (H*W, 4)
            anchors = cell[None] + shifts[:, None]                              # (H*W, A, 4)
            anchors_per_level.append(anchors.reshape(-1, 4))
        return anchors_per_level

    def forward(self, feat_maps: list[Tensor]) -> Tensor:
        """Sinh + concat anchor cho 1 ảnh: (total, 4)."""
        shapes = [(f.shape[2], f.shape[3]) for f in feat_maps]
        strides = [2 ** (i + 3) for i in range(len(feat_maps))]  # 8, 16, 32, 64, 128
        anchors = self.grid_anchors(shapes, strides)
        return torch.cat(anchors, dim=0)
