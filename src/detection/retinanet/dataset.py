"""Dataset + DataLoader cho RetinaNet (đọc nhãn YOLO format)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.detection.utils import xywhn2xyxy
from src.utils.common import PROJECT_ROOT, imread_unicode, letterbox
from src.utils.logger import get_logger

log = get_logger(__name__)

DET_ROOT = PROJECT_ROOT / "dataset" / "detection_dataset"

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


class DetectionDataset(Dataset):
    """Đọc ảnh + nhãn YOLO, letterbox về imgsz×imgsz, normalize ImageNet."""

    def __init__(self, split: str, img_size: int = 640) -> None:
        self.img_dir = DET_ROOT / "images" / split
        self.lbl_dir = DET_ROOT / "labels" / split
        self.img_size = img_size
        self.files = sorted(
            [p for p in self.img_dir.glob("*.jpg")] + [p for p in self.img_dir.glob("*.png")]
        )
        if not self.files:
            raise FileNotFoundError(f"Không tìm thấy ảnh trong {self.img_dir}")
        log.info("[retinanet] Dataset %s: %d ảnh", split, len(self.files))

    def __len__(self) -> int:
        return len(self.files)

    def __getitem__(self, idx: int):
        img_path = self.files[idx]
        image = imread_unicode(img_path)

        # Đọc nhãn YOLO (xywh chuẩn hoá)
        boxes: list[list[float]] = []
        lbl_path = self.lbl_dir / f"{img_path.stem}.txt"
        if lbl_path.exists():
            with open(lbl_path, encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 5:
                        b = xywhn2xyxy(" ".join(parts), image.shape[1], image.shape[0])
                        boxes.append(list(b.xyxy))

        # Letterbox
        lb_img, scale, (pad_w, pad_h) = letterbox(image, (self.img_size, self.img_size))
        if boxes:
            boxes_t = np.array(boxes, dtype=np.float32) * scale + np.array([pad_w, pad_h] * 2)
        else:
            boxes_t = np.zeros((0, 4), dtype=np.float32)

        # RGB + normalize
        rgb = lb_img[..., ::-1].astype(np.float32) / 255.0
        rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        tensor = torch.from_numpy(rgb).permute(2, 0, 1)

        target = {
            "boxes": torch.from_numpy(boxes_t),
            "labels": torch.zeros(len(boxes_t), dtype=torch.int64),  # chỉ 1 class: license_plate
        }
        return tensor, target


def collate_fn(batch: list) -> tuple[torch.Tensor, list[dict]]:
    """Pad boxes về cùng số lượng trong batch (giá trị -1 = không hợp lệ)."""
    images = torch.stack([b[0] for b in batch])
    max_n = max(len(b[1]["boxes"]) for b in batch)
    bsz = len(batch)
    boxes = torch.full((bsz, max_n, 4), -1.0)
    labels = torch.full((bsz, max_n), -1, dtype=torch.int64)
    for i, b in enumerate(batch):
        n = len(b[1]["boxes"])
        if n:
            boxes[i, :n] = b[1]["boxes"]
            labels[i, :n] = b[1]["labels"]
    targets = [{"boxes": boxes[i], "labels": labels[i]} for i in range(bsz)]
    return images, targets


def build_dataloader(split: str, img_size: int, batch: int, workers: int = 2) -> DataLoader:
    ds = DetectionDataset(split, img_size)
    shuffle = split == "train"
    return DataLoader(
        ds,
        batch_size=batch,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=shuffle,  # tránh batch 1 ảnh gây bất ổn BN
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
    )


def read_gt_boxes(split: str) -> dict[str, list]:
    """Đọc toàn bộ GT (pixel) của 1 split: {tên_file: [Box, ...]} — dùng cho val mAP."""
    from src.detection.base import Box

    gts: dict[str, list] = {}
    img_dir = DET_ROOT / "images" / split
    lbl_dir = DET_ROOT / "labels" / split
    for img_path in list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")):
        lbl_path = lbl_dir / f"{img_path.stem}.txt"
        boxes = []
        if lbl_path.exists():
            image = imread_unicode(img_path)
            with open(lbl_path, encoding="utf-8") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 5:
                        boxes.append(xywhn2xyxy(" ".join(parts), image.shape[1], image.shape[0]))
        gts[img_path.name] = boxes
    return gts
