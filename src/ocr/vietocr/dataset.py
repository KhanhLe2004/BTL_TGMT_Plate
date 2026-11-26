"""Dataset + DataLoader cho VietOCR (RGB, H×W, encode vocab).

Sửa so với bản cũ:
  - KHÔNG deskew (deskew làm hỏng 37% ảnh).
  - Augmentation mạnh khi train (src/ocr/augment.py).
  - Sinh cả layout 1 dòng / 2 dòng ghép ngang để train max-confidence.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.ocr_labels import read_ocr_labels
from src.ocr.augment import augment_plate
from src.ocr.preprocess import limit_image_side, shape_from_crop, split_two_rows
from src.utils.common import imread_unicode, resize_pad
from src.utils.logger import get_logger

log = get_logger(__name__)


class VietOCRDataset(Dataset):
    """Crop biển số → tensor RGB (3, H, W) + chuỗi chỉ số vocab ([sos, ..., eos]).

    Args:
        layout:
            - "auto": train/val — biển 2 dòng thì tách ghép ngang, biển 1 dòng
              giữ nguyên (giống pipeline đã hội tụ; maxconf chỉ dùng lúc
              inference để chọn giữa 2 layout).
            - "none": luôn giữ nguyên ảnh gốc (dùng cho val để so layout).
            - "split": luôn tách 2 dòng ghép ngang (dùng cho val maxconf).
            - "heuristic": tách nếu shape != wide.
        augment: bật augmentation (chỉ train).
    """

    def __init__(
        self,
        labels_path: str | Path,
        vocab,
        img_size: tuple[int, int] = (32, 256),
        augment: bool = False,
        layout: str = "auto",
        strength: str = "normal",
    ) -> None:
        self.labels = read_ocr_labels(labels_path)
        self.vocab = vocab
        self.img_h, self.img_w = img_size
        self.augment = augment
        self.layout = layout
        self.strength = strength
        self._shape_cache: dict[str, str] = {}
        log.info(
            "[vietocr] Dataset %s: %d mẫu | %dx%d | augment=%s | layout=%s",
            Path(labels_path).name, len(self.labels), self.img_w, self.img_h, augment, layout,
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
        if self.layout == "heuristic":
            return image if shape == "wide" else split_two_rows(image)
        # auto: luôn dùng layout đã học (split cho 2 dòng). Không train ảnh
        # 2 dòng nguyên bản vì model pretrained chỉ đọc 1 dòng; maxconf ở
        # inference vẫn thử cả 2 và chọn confidence cao hơn.
        return image if shape == "wide" else split_two_rows(image)

    def __getitem__(self, idx: int):
        img_path, text = self.labels[idx]
        image = imread_unicode(img_path)
        shape = self._shape(img_path, image)
        image = self._apply_layout(image, shape)
        image = limit_image_side(image, 1280)
        if self.augment:
            image = augment_plate(image, strength=self.strength)

        rgb = image[..., ::-1]  # BGR → RGB
        resized = resize_pad(rgb, (self.img_h, self.img_w))
        tensor = torch.from_numpy(resized.astype(np.float32) / 255.0).permute(2, 0, 1)
        word = self.vocab.encode(text)  # [sos] + ids + [eos]
        return tensor, torch.tensor(word, dtype=torch.long)


def collate_fn(batch: list) -> tuple:
    """Pad tgt về cùng độ dài; tgt_output = tgt_input dịch phải; mask vị trí eos/pad."""
    images = torch.stack([b[0] for b in batch])
    max_len = max(len(b[1]) for b in batch)
    bsz = len(batch)

    tgt_input = torch.zeros(bsz, max_len, dtype=torch.long)
    tgt_output = torch.zeros(bsz, max_len, dtype=torch.long)
    tgt_padding_mask = torch.zeros(bsz, max_len, dtype=torch.bool)

    for i, b in enumerate(batch):
        w = b[1]
        length = len(w)
        tgt_input[i, :length] = w
        tgt_output[i, : length - 1] = w[1:]
        tgt_padding_mask[i, length - 1 :] = True  # eos + pad không tính loss

    return images, tgt_input, tgt_output, tgt_padding_mask


def build_dataloader(
    labels_path: str | Path,
    vocab,
    img_size: tuple[int, int],
    batch: int,
    workers: int = 0,
    shuffle: bool = True,
    augment: bool = False,
    layout: str = "auto",
    strength: str = "normal",
) -> DataLoader:
    ds = VietOCRDataset(
        labels_path, vocab, img_size, augment=augment, layout=layout, strength=strength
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
