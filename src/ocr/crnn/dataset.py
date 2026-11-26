"""Dataset + DataLoader cho CRNN (CTC).

Sửa so với bản cũ:
  - KHÔNG deskew.
  - Augmentation mạnh (src/ocr/augment.py).
  - Hỗ trợ RGB cho backbone VGG19-BN pretrained (khuyến nghị) hoặc grayscale
    cho kiến trúc CRNN cũ.
  - Layout: biển 2 dòng được tách + ghép ngang (1 dòng) — khớp nhãn row1+row2;
    biển 1 dòng giữ nguyên. Không train layout 2 dòng nguyên bản vì CTC 1D
    không đọc được 2 dòng.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.ocr_labels import read_ocr_labels
from src.ocr.augment import augment_plate
from src.ocr.preprocess import limit_image_side, shape_from_crop, split_two_rows
from src.utils.common import imread_unicode, resize_pad
from src.utils.logger import get_logger

log = get_logger(__name__)


class OCRDataset(Dataset):
    """Crop biển số → tensor + chuỗi chỉ số (1..C, blank=0)."""

    def __init__(
        self,
        labels_path: str | Path,
        charset: str,
        img_size: tuple[int, int] = (32, 256),
        augment: bool = False,
        rgb: bool = True,
        layout: str = "heuristic",
        strength: str = "normal",
    ) -> None:
        self.labels = read_ocr_labels(labels_path)
        self.charset = charset
        self.char2idx = {c: i + 1 for i, c in enumerate(charset)}  # blank=0
        self.img_h, self.img_w = img_size
        self.augment = augment
        self.rgb = rgb
        self.layout = layout
        self.strength = strength
        self._shape_cache: dict[str, str] = {}
        log.info(
            "[crnn] Dataset %s: %d mẫu | %dx%d | rgb=%s | augment=%s | layout=%s",
            Path(labels_path).name, len(self.labels), self.img_w, self.img_h, rgb, augment, layout,
        )

    def __len__(self) -> int:
        return len(self.labels)

    def _shape(self, path: Path, image: np.ndarray) -> str:
        key = str(path)
        shape = self._shape_cache.get(key)
        if shape is None:
            shape = shape_from_crop(image)
            self._shape_cache[key] = shape
        return shape

    def _apply_layout(self, image: np.ndarray, shape: str) -> np.ndarray:
        if self.layout == "none":
            return image
        if self.layout == "split":
            return split_two_rows(image)
        # heuristic / auto
        return image if shape == "wide" else split_two_rows(image)

    def __getitem__(self, idx: int):
        img_path, text = self.labels[idx]
        image = imread_unicode(img_path)
        shape = self._shape(img_path, image)
        image = self._apply_layout(image, shape)
        image = limit_image_side(image, 1280)
        if self.augment:
            image = augment_plate(image, strength=self.strength)

        if self.rgb:
            rgb = image[..., ::-1]  # BGR → RGB
            resized = resize_pad(rgb, (self.img_h, self.img_w))
            tensor = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1)
        else:
            gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            resized = resize_pad(gray, (self.img_h, self.img_w))
            tensor = torch.from_numpy(resized.astype(np.float32) / 255.0)
            tensor = (tensor - 0.5) / 0.5
            tensor = tensor.unsqueeze(0)  # (1, H, W)

        indices = [self.char2idx.get(c, 0) for c in text]
        indices = [i for i in indices if i != 0]  # bỏ kí tự ngoài charset (nếu có)
        return tensor, torch.tensor(indices, dtype=torch.long)


def collate_fn(batch: list) -> tuple:
    images = torch.stack([b[0] for b in batch])
    lengths = torch.tensor([len(b[1]) for b in batch], dtype=torch.long)
    max_len = max(int(lengths.max()), 1)
    targets = torch.full((len(batch), max_len), 0, dtype=torch.long)  # pad = blank
    for i, b in enumerate(batch):
        targets[i, : len(b[1])] = b[1]
    return images, targets, lengths


def build_dataloader(
    labels_path: str | Path,
    charset: str,
    img_size: tuple[int, int],
    batch: int,
    workers: int = 0,
    shuffle: bool = True,
    augment: bool = False,
    rgb: bool = True,
    layout: str = "heuristic",
    strength: str = "normal",
) -> DataLoader:
    ds = OCRDataset(
        labels_path,
        charset,
        img_size,
        augment=augment,
        rgb=rgb,
        layout=layout,
        strength=strength,
    )
    return DataLoader(
        ds,
        batch_size=batch,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=shuffle,
        persistent_workers=workers > 0,
        prefetch_factor=4 if workers > 0 else None,
    )
