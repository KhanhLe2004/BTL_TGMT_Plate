"""PARSeq wrapper (official baudm/parseq) cho interface BaseOCR.

- Zero-shot: dùng pretrained PARSeq chính thức (charset 94 ASCII).
- Fine-tune: nếu có checkpoints/ocr/parseq_best.pth (charset 32 ký tự VN),
  wrapper tự nạp checkpoint đó.
- Hỗ trợ recognize_oriented() kế thừa từ BaseOCR (deskew + 4 hướng).
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch

from src.ocr.base import BaseOCR, OcrResult
from src.ocr.preprocess import to_single_line
from src.utils.common import PROJECT_ROOT, load_yaml
from src.utils.logger import get_logger

log = get_logger(__name__)

DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "ocr" / "parseq.yaml"
DEFAULT_WEIGHTS = "checkpoints/ocr/parseq_best.pth"


class PARSeqModel(BaseOCR):
    """PARSeq official model, input RGB 32x128, giải mã AR."""

    name = "parseq"

    def __init__(
        self,
        weights_path: str | None = DEFAULT_WEIGHTS,
        config_path: str | Path = DEFAULT_CONFIG,
        device: str = "cuda",
    ) -> None:
        super().__init__(weights_path, config_path, device)
        self.cfg = load_yaml(config_path)
        self.vocab = self.cfg.get("vocab", "0123456789ABCDEFGHKLMNPRSTUVXYZĐ")
        self.img_size = (int(self.cfg.get("img_h", 32)), int(self.cfg.get("img_w", 128)))
        self.max_label_length = int(self.cfg.get("max_label_length", 25))
        self.decode_ar = bool(self.cfg.get("decode_ar", True))
        self.refine_iters = int(self.cfg.get("refine_iters", 1))

    def load(self) -> None:
        if not torch.cuda.is_available() and self.device.startswith("cuda"):
            log.warning("CUDA không khả dụng — PARSeq chạy CPU")
            self.device = "cpu"

        # Tạo model: có checkpoint fine-tune -> charset 32 VN; chưa có -> zero-shot official.
        weights = Path(self.weights_path) if self.weights_path else None
        if weights is not None and not weights.is_absolute():
            weights = PROJECT_ROOT / weights
        if weights is not None and weights.exists():
            model = torch.hub.load(
                "baudm/parseq", "parseq", pretrained=False, trust_repo=True,
                charset_train=self.vocab, charset_test=self.vocab,
                max_label_length=self.max_label_length,
                decode_ar=self.decode_ar, refine_iters=self.refine_iters,
            )
            ckpt = torch.load(weights, map_location="cpu", weights_only=False)
            state = ckpt.get("model", ckpt.get("state_dict", ckpt)) if isinstance(ckpt, dict) else ckpt
            # Lightning checkpoint có prefix "model." — bỏ để khớp model.model.
            if isinstance(state, dict) and state and all(
                k.startswith("model.") for k in state
            ):
                state = {k.removeprefix("model."): v for k, v in state.items()}
            missing = model.model.load_state_dict(state, strict=False)
            log.info("[parseq] Đã nạp fine-tuned: %s | missing=%d",
                     weights, len(missing.missing_keys))
        else:
            # Zero-shot: dùng đúng charset 94 của pretrained.
            model = torch.hub.load(
                "baudm/parseq", "parseq", pretrained=True, trust_repo=True,
                decode_ar=self.decode_ar, refine_iters=self.refine_iters,
            )
            log.warning(
                "[parseq] Chưa có %s — dùng pretrained official zero-shot (chưa fine-tune tiếng Việt). "
                "Train: python training/train_ocr_parseq.py", DEFAULT_WEIGHTS,
            )

        model.eval().to(self.device)
        self._model = model

    @torch.inference_mode()
    def recognize(self, image: np.ndarray, plate_shape: str | None = None) -> OcrResult:
        if not hasattr(self, "_model"):
            self.load()

        t0 = time.perf_counter()
        line = to_single_line(image, plate_shape)  # 2 dòng -> hstack
        rgb = cv2.cvtColor(line, cv2.COLOR_BGR2RGB)
        h, w = self.img_size
        rgb = cv2.resize(rgb, (w, h), interpolation=cv2.INTER_CUBIC)
        x = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        x = ((x - 0.5) / 0.5).to(self.device)
        logits = self._model(x)
        probs = logits.softmax(-1)
        preds, confs = self._model.tokenizer.decode(probs)
        text = preds[0] if preds else ""
        # pretrained official trả lowercase; label VN dùng uppercase.
        text = text.upper()
        probs = confs[0] if confs else None
        if probs is not None and len(text) > 0:
            # probs có thêm xác suất EOS ở cuối — bỏ để khớp từng ký tự.
            char_confs = [float(v) for v in probs[: len(text)].tolist()]
            conf = float(sum(char_confs) / len(char_confs))
        else:
            char_confs = []
            conf = float(probs.mean()) if probs is not None and probs.numel() else 0.0

        return OcrResult(
            text=text,
            confidence=max(conf, 0.0),
            char_confidences=char_confs,
            time_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def unload(self) -> None:
        if hasattr(self, "_model"):
            del self._model
            import gc

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
