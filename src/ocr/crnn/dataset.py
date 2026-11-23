"""Dataset + DataLoader cho CRNN (ảnh xám 32×128, encode CTC)."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.ocr_labels import read_ocr_labels
from src.ocr.preprocess import deskew_plate, shape_from_crop, split_two_rows
from src.utils.common import imread_unicode, resize_pad
from src.utils.logger import get_logger

log = get_logger(__name__)


class OCRDataset(Dataset):
    """Crop biển số → tensor (1, H, W) xám + chuỗi chỉ số (1..C, blank=0).

    Biển 2 dòng (vuông/cao) được TÁCH 2 DÒNG + GHÉP NGANG thành 1 dòng
    trước khi resize — khớp thứ tự kí tự của nhãn (row1 + row2).
    """

    def __init__(
        self,
        labels_path: str | Path,
        charset: str,
        img_size: tuple[int, int] = (32, 128),
        augment: bool = False,
    ) -> None:
        self.labels = read_ocr_labels(labels_path)
        self.charset = charset
        self.char2idx = {c: i + 1 for i, c in enumerate(charset)}  # blank=0
        self.img_h, self.img_w = img_size
        self.augment = augment
        # Cache shape theo từng crop: dùng cùng phép đo với pipeline inference.
        self._shape_cache: dict[str, str] = {}
        log.info("[crnn] Dataset %s: %d mẫu (augment=%s)", Path(labels_path).name, len(self.labels), augment)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img_path, text = self.labels[idx]
        image = deskew_plate(imread_unicode(img_path))
        shape = self._shape_cache.get(img_path.name)
        if shape is None:
            shape = shape_from_crop(image)
            self._shape_cache[img_path.name] = shape
        # Biển 2 dòng → tách + ghép ngang thành 1 dòng (đúng thứ tự nhãn)
        if shape != "wide":
            image = split_two_rows(image)
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        resized = resize_pad(gray, (self.img_h, self.img_w))

        # Augmentation nhẹ (chỉ khi train): brightness/contrast/blur/rotate
        if self.augment:
            resized = self._augment(resized)

        tensor = torch.from_numpy(resized.astype(np.float32) / 255.0)
        tensor = (tensor - 0.5) / 0.5
        tensor = tensor.unsqueeze(0)  # (1, H, W)

        indices = [self.char2idx.get(c, 0) for c in text]
        indices = [i for i in indices if i != 0]  # bỏ kí tự ngoài charset (nếu có)
        return tensor, torch.tensor(indices, dtype=torch.long)

    @staticmethod
    def _augment(img: np.ndarray) -> np.ndarray:
        """Augmentation nhẹ cho ảnh xám — chống overfit."""
        import random

        # Brightness / contrast
        if random.random() < 0.7:
            alpha = 1.0 + random.uniform(-0.25, 0.25)  # contrast
            beta = random.uniform(-25, 25)             # brightness
            img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
        # Blur nhẹ
        if random.random() < 0.3:
            img = cv2.GaussianBlur(img, (3, 3), 0)
        # Xoay nhẹ ±3°
        if random.random() < 0.3:
            h, w = img.shape[:2]
            angle = random.uniform(-3, 3)
            m = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            img = cv2.warpAffine(img, m, (w, h), borderValue=255)
        # Nhiễu muối tiêu nhẹ
        if random.random() < 0.2:
            noise = img.copy()
            mask = np.random.random(img.shape) < 0.005
            noise[mask] = 0
            img = noise
        return img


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
    workers: int = 2,
    shuffle: bool = True,
    augment: bool = False,
) -> DataLoader:
    ds = OCRDataset(labels_path, charset, img_size, augment=augment)
    return DataLoader(
        ds,
        batch_size=batch,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=shuffle,
    )
