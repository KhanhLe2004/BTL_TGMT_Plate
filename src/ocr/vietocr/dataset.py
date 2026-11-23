"""Dataset + DataLoader cho VietOCR (RGB 32×128, encode vocab)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from src.data.ocr_labels import read_ocr_labels
from src.ocr.preprocess import deskew_plate, shape_from_crop, split_two_rows
from src.utils.common import imread_unicode, resize_pad
from src.utils.logger import get_logger

log = get_logger(__name__)


class VietOCRDataset(Dataset):
    """Crop biển số → tensor RGB (3, H, W) + chuỗi chỉ số vocab ([sos, ..., eos]).

    Biển 2 dòng được tách + ghép ngang thành 1 dòng (khớp thứ tự nhãn).
    """

    def __init__(self, labels_path: str | Path, vocab, img_size: tuple[int, int] = (32, 128)) -> None:
        self.labels = read_ocr_labels(labels_path)
        self.vocab = vocab
        self.img_h, self.img_w = img_size
        self._shape_cache: dict[str, str] = {}
        log.info("[vietocr] Dataset %s: %d mẫu", Path(labels_path).name, len(self.labels))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int):
        img_path, text = self.labels[idx]
        image = deskew_plate(imread_unicode(img_path))
        shape = self._shape_cache.get(img_path.name)
        if shape is None:
            shape = shape_from_crop(image)
            self._shape_cache[img_path.name] = shape
        # Biển 2 dòng → tách + ghép ngang thành 1 dòng
        if shape != "wide":
            image = split_two_rows(image)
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
    workers: int = 2,
    shuffle: bool = True,
) -> DataLoader:
    ds = VietOCRDataset(labels_path, vocab, img_size)
    return DataLoader(
        ds,
        batch_size=batch,
        shuffle=shuffle,
        num_workers=workers,
        collate_fn=collate_fn,
        pin_memory=True,
        drop_last=shuffle,
    )
