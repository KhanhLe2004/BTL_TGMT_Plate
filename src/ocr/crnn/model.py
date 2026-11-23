"""CRNN: CNN + BiLSTM + CTC.

Hỗ trợ 2 backbone:
  1. `custom`  — CNN tự build (kiến trúc cũ, train from scratch).
  2. `vgg19_bn` — VGG19-BN pretrained (ImageNet + fine-tune biển số từ VietOCR),
     cho kết quả tốt hơn nhiều với dataset nhỏ. Vẫn là CRNN: CNN + BiLSTM + CTC.

Sửa so với bản cũ:
  - KHÔNG deskew.
  - Hỗ trợ RGB + VGG backbone.
  - Layout heuristic (tách 2 dòng) hoặc max-confidence.
  - img_size / rgb lấy từ config của checkpoint để tương thích checkpoint cũ.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
from torch import Tensor

from src.ocr.base import BaseOCR, OcrResult
from src.ocr.preprocess import layout_variants, shape_from_crop, to_single_line
from src.utils.common import PROJECT_ROOT, load_yaml, resize_pad
from src.utils.logger import get_logger

log = get_logger(__name__)

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "ocr" / "crnn.yaml"
BLANK_IDX = 0  # quy ước CTCLoss (blank=0)
DEFAULT_WEIGHTS = "checkpoints/ocr/crnn_final_best.pth"
FALLBACK_WEIGHTS = [
    "checkpoints/ocr/crnn_v2_best.pth",
    "checkpoints/ocr/crnn_best_v1.pth",
    "checkpoints/ocr/crnn_last.pth",
]


def _greedy_decode_logits(logits: Tensor, charset: str) -> tuple[list[str], list[float]]:
    """CTC greedy decode cho batch. Returns (texts, confidences)."""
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
                chars.append(charset[idx - 1])
                confs.append(float(max_probs[t, b]))
            prev = idx
        texts.append("".join(chars))
        confidences.append(sum(confs) / len(confs) if confs else 0.0)
    return texts, confidences


def _char_confs_logits(logits: Tensor, charset: str, sample: int = 0) -> list[float]:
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
# Kiến trúc 1: CNN tự build (tương thích checkpoint cũ)
# ============================================================
class CRNN(nn.Module):
    """CNN + BiLSTM + CTC. `charset` = chuỗi kí tự (không gồm blank)."""

    def __init__(self, charset: str, hidden: int = 256, num_lstm_layers: int = 2) -> None:
        super().__init__()
        self.charset = charset
        self.num_classes = len(charset) + 1  # + blank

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
        self.bn_seq = nn.BatchNorm1d(512)
        self.lstm = nn.LSTM(
            input_size=512, hidden_size=hidden, num_layers=num_lstm_layers,
            bidirectional=True, batch_first=False,
        )
        self.fc = nn.Linear(hidden * 2, self.num_classes)

    def forward(self, x: Tensor) -> Tensor:
        conv = self.cnn(x)
        conv = conv.squeeze(2)
        conv = self.bn_seq(conv)
        conv = conv.permute(2, 0, 1)
        seq, _ = self.lstm(conv)
        return self.fc(seq)

    def greedy_decode(self, logits: Tensor) -> tuple[list[str], list[float]]:
        return _greedy_decode_logits(logits, self.charset)

    @torch.no_grad()
    def decode_with_char_conf(self, logits: Tensor) -> tuple[str, float, list[float]]:
        texts, confs = self.greedy_decode(logits)
        return texts[0], confs[0], _char_confs_logits(logits, self.charset, 0)


# ============================================================
# Kiến trúc 2: VGG19-BN pretrained + BiLSTM + CTC
# ============================================================
class VGGCRNN(nn.Module):
    """CRNN dùng VGG19-BN pretrained, input RGB, output width-only sequence."""

    def __init__(
        self,
        charset: str,
        hidden: int = 256,
        num_lstm_layers: int = 2,
        cnn_cfg: dict | None = None,
        pretrained_path: str | Path | None = None,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        from vietocr.model.backbone.cnn import CNN

        self.charset = charset
        self.num_classes = len(charset) + 1
        cfg = dict(cnn_cfg or {})
        cfg["pretrained"] = False
        cfg.setdefault("hidden", 256)
        cfg.setdefault("dropout", dropout)
        self.cnn = CNN("vgg19_bn", **cfg)
        self.feature_dim = int(cfg["hidden"])
        self.bn_seq = nn.BatchNorm1d(self.feature_dim)
        self.lstm = nn.LSTM(
            input_size=self.feature_dim,
            hidden_size=hidden,
            num_layers=num_lstm_layers,
            bidirectional=True,
            batch_first=False,
            dropout=dropout if num_lstm_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden * 2, self.num_classes)

        if pretrained_path:
            self.load_pretrained_cnn(pretrained_path)

    def load_pretrained_cnn(self, path: str | Path) -> None:
        p = Path(path)
        if not p.exists():
            log.warning("[crnn] Không thấy pretrained backbone: %s — train từ ImageNet/random", p)
            return
        ck = torch.load(p, map_location="cpu", weights_only=True)
        sd = ck.get("model", ck) if isinstance(ck, dict) else ck
        sub = {k[len("cnn."):]: v for k, v in sd.items() if k.startswith("cnn.")}
        if not sub:
            sub = {k: v for k, v in sd.items() if k.startswith("model.")}
        if not sub:
            log.warning("[crnn] Checkpoint %s không có cnn.* — bỏ qua pretrained CNN", p)
            return
        missing, unexpected = self.cnn.load_state_dict(sub, strict=False)
        log.info(
            "[crnn] Nạp pretrained CNN từ %s | missing=%d unexpected=%d",
            p, len(missing), len(unexpected),
        )

    def forward(self, x: Tensor) -> Tensor:
        """x: (B, 3, 32, W) → logits (T, B, C)."""
        feat = self.cnn.model.features(x)          # (B, 512, Hf, Wf)
        feat = self.cnn.model.dropout(feat)
        feat = self.cnn.model.last_conv_1x1(feat)  # (B, 256, Hf, Wf)
        feat = feat.mean(dim=2)                    # gộp chiều cao → (B, 256, Wf)
        feat = self.bn_seq(feat)
        seq = feat.permute(2, 0, 1)                # (Wf, B, 256)
        seq, _ = self.lstm(seq)
        return self.fc(seq)

    def greedy_decode(self, logits: Tensor) -> tuple[list[str], list[float]]:
        return _greedy_decode_logits(logits, self.charset)

    @torch.no_grad()
    def decode_with_char_conf(self, logits: Tensor) -> tuple[str, float, list[float]]:
        texts, confs = self.greedy_decode(logits)
        return texts[0], confs[0], _char_confs_logits(logits, self.charset, 0)


# ============================================================
# Wrapper theo interface chung
# ============================================================
class CRNNModel(BaseOCR):
    """CRNN self-built — tuân thủ BaseOCR."""

    name = "crnn"

    def __init__(
        self,
        weights_path: str = DEFAULT_WEIGHTS,
        config_path: str | Path = DEFAULT_CONFIG,
        device: str = "cuda",
    ) -> None:
        super().__init__(weights_path, config_path, device)
        self.img_size = (32, 256)
        self.rgb = True
        self.layout = "heuristic"
        self.layout_margin = 0.05
        self.decode = "greedy"
        self.beam_size = 10
        self.beam_valid_first = False

    def _resolve_weights(self) -> Path:
        p = Path(self.weights_path)
        if p.exists():
            return p
        for rel in FALLBACK_WEIGHTS:
            cand = PROJECT_ROOT / rel
            if cand.exists():
                log.warning("[crnn] Không thấy %s — dùng fallback %s", p, cand)
                return cand
        return p

    def load(self) -> None:
        cfg = load_yaml(self.config_path)
        self.cfg = cfg
        weights = self._resolve_weights()
        if not weights.exists():
            raise FileNotFoundError(
                f"Không tìm thấy checkpoint CRNN: {weights}. "
                "Train trước: python training/train_ocr_crnn.py"
            )
        ckpt = torch.load(weights, map_location="cpu", weights_only=True)
        state = ckpt["model"]
        ck_cfg = ckpt.get("config") or {}
        m_cfg = ck_cfg.get("model") or {}
        is_vgg = any(k.startswith("cnn.model.") for k in state)

        if is_vgg:
            cnn_cfg = ck_cfg.get("cnn") or {
                "ss": [[2, 2], [2, 2], [2, 1], [2, 1], [1, 1]],
                "ks": [[2, 2], [2, 2], [2, 1], [2, 1], [1, 1]],
                "hidden": m_cfg.get("backbone_channels", 256),
                "dropout": m_cfg.get("dropout", 0.1),
            }
            model = VGGCRNN(
                charset=cfg["charset"],
                hidden=int(m_cfg.get("hidden", 256)),
                num_lstm_layers=int(m_cfg.get("num_lstm_layers", 2)),
                cnn_cfg=cnn_cfg,
                pretrained_path=None,
            )
            self.rgb = bool(m_cfg.get("rgb", True))
        else:
            model = CRNN(
                charset=cfg["charset"],
                hidden=int(m_cfg.get("hidden", 256)),
                num_lstm_layers=int(m_cfg.get("num_lstm_layers", 2)),
            )
            self.rgb = False

        model.load_state_dict(state)
        model.to(self.device).eval()
        self._model = model
        self.weights_path = str(weights)
        self.img_size = (
            int(m_cfg.get("img_h", 32)),
            int(m_cfg.get("img_w", 128 if not is_vgg else 256)),
        )
        inf_cfg = cfg.get("inference") or {}
        self.layout = inf_cfg.get("layout", "heuristic")
        self.layout_margin = float(inf_cfg.get("layout_margin", 0.05))
        self.decode = str(inf_cfg.get("decode", "greedy"))
        self.beam_size = int(inf_cfg.get("beam_size", 10))
        self.beam_valid_first = bool(inf_cfg.get("beam_valid_first", False))
        log.info(
            "[crnn] Đã nạp weights: %s | %s | %dx%d | rgb=%s | layout=%s | decode=%s",
            weights, type(model).__name__, self.img_size[1], self.img_size[0],
            self.rgb, self.layout, self.decode,
        )

    def _to_tensor(self, image: np.ndarray) -> torch.Tensor:
        if self.rgb:
            if image.ndim == 2:
                image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            rgb = image[..., ::-1]
            resized = resize_pad(rgb, self.img_size)
            return (
                torch.from_numpy(resized.astype(np.float32) / 255.0)
                .permute(2, 0, 1)
                .unsqueeze(0)
                .to(self.device)
            )
        gray = image if image.ndim == 2 else cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        resized = resize_pad(gray, self.img_size)
        return (
            torch.from_numpy(resized.astype(np.float32) / 255.0)
            .sub_(0.5)
            .div_(0.5)
            .unsqueeze(0)
            .unsqueeze(0)
            .to(self.device)
        )

    def recognize(self, image: np.ndarray, plate_shape: str | None = None) -> OcrResult:
        if not hasattr(self, "_model"):
            self.load()

        t0 = time.perf_counter()
        if self.layout == "maxconf":
            variants = layout_variants(image)
        elif self.layout == "shape_margin":
            variants = layout_variants(image)
        else:
            shape = plate_shape if plate_shape is not None else shape_from_crop(image)
            variants = [to_single_line(image, shape)]

        decoded = []
        for variant in variants:
            tensor = self._to_tensor(variant)
            with torch.no_grad():
                logits = self._model(tensor)
            if self.decode == "beam":
                from src.ocr.crnn.beam import ctc_beam_search
                from src.ocr.postprocess import parse_plate

                cands = ctc_beam_search(
                    logits, self._model.charset, beam_size=self.beam_size
                )
                chosen = cands[0] if cands else ("", -1e30)
                if self.beam_valid_first and len(cands) > 1:
                    shape = shape_from_crop(image)
                    top_score = chosen[1]
                    for cand_text, cand_score in cands:
                        if top_score - cand_score > 1.0:
                            break
                        if parse_plate(cand_text, plate_shape=shape).is_valid:
                            chosen = (cand_text, cand_score)
                            break
                text, score = chosen
                conf = float(np.exp(score / max(len(text), 1))) if text else 0.0
                char_confs = [conf] * len(text)
            else:
                text, conf, char_confs = self._model.decode_with_char_conf(logits)
            decoded.append((text, conf, char_confs))

        if not decoded:
            best_text, best_conf, best_chars = "", 0.0, []
        elif len(decoded) == 1:
            best_text, best_conf, best_chars = decoded[0]
        elif self.layout == "maxconf":
            wide, split = decoded[0], decoded[1]
            best_text, best_conf, best_chars = split if split[1] >= wide[1] else wide
        else:
            wide, split = decoded[0], decoded[1]
            shape = shape_from_crop(image)
            m = self.layout_margin
            if shape == "wide":
                best_text, best_conf, best_chars = split if split[1] > wide[1] + m else wide
            else:
                best_text, best_conf, best_chars = wide if wide[1] > split[1] + m else split

        time_ms = (time.perf_counter() - t0) * 1000.0
        return OcrResult(
            text=best_text,
            confidence=max(best_conf, 0.0),
            char_confidences=best_chars,
            time_ms=time_ms,
        )

    def unload(self) -> None:
        if hasattr(self, "_model"):
            del self._model
        import gc

        gc.collect()
