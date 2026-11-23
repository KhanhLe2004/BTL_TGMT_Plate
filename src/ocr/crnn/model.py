"""CRNN: CNN extractor + BiLSTM + CTC (kiến trúc kinh điển Shi et al. 2017).

Input:  ảnh xám (1, H=32, W=128)
Output: logits (T, B, C) cho CTCLoss — blank index = 0, charset từ index 1.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from src.ocr.base import BaseOCR, OcrResult
from src.ocr.preprocess import deskew_plate, to_single_line
from src.utils.common import load_yaml, resize_pad
from src.utils.logger import get_logger

log = get_logger(__name__)

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "ocr" / "crnn.yaml"
BLANK_IDX = 0  # quy ước CTCLoss (blank=0)


class CRNN(nn.Module):
    """CNN + BiLSTM + CTC. `charset` = chuỗi kí tự (không gồm blank)."""

    def __init__(
        self,
        charset: str,
        hidden: int = 256,
        num_lstm_layers: int = 2,
    ) -> None:
        super().__init__()
        self.charset = charset
        self.num_classes = len(charset) + 1  # + blank

        # ---- CNN extractor (ảnh xám 32×128 → 512×(1×32)) ----
        # BatchNorm sau MỌI conv: ổn định feature, tránh bão hoà LSTM
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                       # 16×64

            nn.Conv2d(64, 128, 3, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),                       # 8×32

            nn.Conv2d(128, 256, 3, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),                     # 4×32

            nn.Conv2d(256, 512, 3, padding=1), nn.BatchNorm2d(512), nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),                     # 2×32

            nn.Conv2d(512, 512, 3, padding=1), nn.ReLU(inplace=True),
            nn.MaxPool2d((2, 1)),                     # 1×32
        )
        # Chuẩn hoá feature theo kênh TRƯỚC khi vào LSTM (cực kỳ quan trọng)
        self.bn_seq = nn.BatchNorm1d(512)

        # ---- BiLSTM ----
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden,
            num_layers=num_lstm_layers,
            bidirectional=True,
            batch_first=False,  # input (seq, batch, feature)
        )

        # ---- FC → num_classes ----
        self.fc = nn.Linear(hidden * 2, self.num_classes)

    def forward(self, x: Tensor) -> Tensor:
        """x: (B, 1, H, W) → logits (T, B, C)."""
        conv = self.cnn(x)               # (B, 512, 1, W/4)
        conv = conv.squeeze(2)           # (B, 512, T)
        conv = self.bn_seq(conv)         # chuẩn hoá trước LSTM
        conv = conv.permute(2, 0, 1)     # (T, B, 512)
        seq, _ = self.lstm(conv)         # (T, B, 512)
        logits = self.fc(seq)            # (T, B, C)
        return logits

    # ------------------------------------------------------------------
    @torch.no_grad()
    def greedy_decode(self, logits: Tensor) -> tuple[list[str], list[float]]:
        """CTC greedy decode.

        Returns:
            (texts, confidences) cho từng mẫu trong batch.
        """
        probs = torch.softmax(logits, dim=-1)          # (T, B, C)
        max_probs, max_idx = probs.max(dim=-1)          # (T, B)

        texts: list[str] = []
        confidences: list[float] = []
        for b in range(logits.shape[1]):
            chars: list[str] = []
            confs: list[float] = []
            prev = BLANK_IDX
            for t in range(logits.shape[0]):
                idx = int(max_idx[t, b])
                if idx != BLANK_IDX and idx != prev:
                    chars.append(self.charset[idx - 1])
                    confs.append(float(max_probs[t, b]))
                prev = idx
            texts.append("".join(chars))
            confidences.append(sum(confs) / len(confs) if confs else 0.0)
        return texts, confidences

    @torch.no_grad()
    def decode_with_char_conf(self, logits: Tensor) -> tuple[str, float, list[float]]:
        """Decode 1 mẫu → (text, conf trung bình, conf từng kí tự)."""
        texts, confs = self.greedy_decode(logits)
        return texts[0], confs[0], self._char_confs(logits, 0)

    def _char_confs(self, logits: Tensor, sample: int) -> list[float]:
        probs = torch.softmax(logits, dim=-1)
        max_probs, max_idx = probs.max(dim=-1)
        out: list[float] = []
        prev = BLANK_IDX
        for t in range(logits.shape[0]):
            idx = int(max_idx[t, sample])
            if idx != BLANK_IDX and idx != prev:
                out.append(float(max_probs[t, sample]))
            prev = idx
        return out


# ============================================================
# Wrapper theo interface chung
# ============================================================
class CRNNModel(BaseOCR):
    """CRNN self-built — tuân thủ BaseOCR."""

    name = "crnn"

    def __init__(
        self,
        weights_path: str = "checkpoints/ocr/crnn_best.pth",
        config_path: str | Path = DEFAULT_CONFIG,
        device: str = "cuda",
    ) -> None:
        super().__init__(weights_path, config_path, device)
        self.img_size = (32, 128)

    def load(self) -> None:
        cfg = load_yaml(self.config_path)
        self.cfg = cfg
        self.img_size = (cfg["model"]["img_h"], cfg["model"]["img_w"])
        model = CRNN(
            charset=cfg["charset"],
            hidden=cfg["model"]["hidden"],
            num_lstm_layers=cfg["model"]["num_lstm_layers"],
        )
        ckpt = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"])
        model.to(self.device).eval()
        self._model = model
        log.info("[crnn] Đã nạp weights: %s", self.weights_path)

    def recognize(self, image: np.ndarray, plate_shape: str | None = None) -> OcrResult:
        import time

        if not hasattr(self, "_model"):
            self.load()

        # Chỉnh thẳng biển nghiêng rồi mới tách dòng.
        image = deskew_plate(image)
        image = to_single_line(image, plate_shape)

        # Grayscale + resize pad
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        resized = resize_pad(gray, self.img_size)
        tensor = (
            torch.from_numpy(resized.astype(np.float32) / 255.0)
            .sub_(0.5)
            .div_(0.5)
            .unsqueeze(0)
            .unsqueeze(0)
            .to(self.device)
        )

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self._model(tensor)
        text, conf, char_confs = self._model.decode_with_char_conf(logits)
        time_ms = (time.perf_counter() - t0) * 1000.0
        return OcrResult(text=text, confidence=conf, char_confidences=char_confs, time_ms=time_ms)

    @staticmethod
    def _to_gray(image_bgr: np.ndarray) -> np.ndarray:
        import cv2

        return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)

    def unload(self) -> None:
        if hasattr(self, "_model"):
            del self._model
        import gc

        gc.collect()
