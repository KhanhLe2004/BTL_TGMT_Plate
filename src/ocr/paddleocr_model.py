"""PaddleOCR PP-OCRv4 — BASELINE (zero-shot, không train).

Dùng pretrained tiếng Việt của PaddleOCR để đọc crop biển số.
PaddlePaddle trên Windows chạy CPU — đủ nhanh với crop nhỏ (32×128).
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from src.ocr.base import BaseOCR, OcrResult
from src.ocr.postprocess import fix_confusions
from src.utils.logger import get_logger

log = get_logger(__name__)

DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "ocr" / "paddleocr.yaml"


class PaddleOCRModel(BaseOCR):
    """PaddleOCR baseline — lazy import (paddle là dependency nặng)."""

    name = "paddleocr"

    def __init__(
        self,
        weights_path: str | None = None,   # không dùng (baseline zero-shot)
        config_path: str | Path = DEFAULT_CONFIG,
        device: str = "cpu",
    ) -> None:
        super().__init__(weights_path, config_path, device)

    def load(self) -> None:
        from paddleocr import PaddleOCR

        kwargs: dict = {"lang": "vi", "use_textline_orientation": False}
        # Cho phép ghi đè model name qua config (PP-OCRv4 mobile)
        cfg_path = Path(self.config_path)
        if cfg_path.exists():
            from src.utils.common import load_yaml

            cfg = load_yaml(cfg_path)
            kwargs.update(cfg.get("paddleocr", {}))
        try:
            self._model = PaddleOCR(**kwargs)
        except TypeError:
            # Fallback cho phiên bản paddleocr khác
            kwargs.pop("use_textline_orientation", None)
            self._model = PaddleOCR(**kwargs)
        log.info("[paddleocr] Đã nạp PP-OCRv4 (pretrained tiếng Việt)")

    def recognize(self, image: np.ndarray, plate_shape: str | None = None) -> OcrResult:
        if not hasattr(self, "_model"):
            self.load()

        # Cùng chuẩn hoá 1 dòng như CRNN/VietOCR (công bằng khi so sánh)
        from src.ocr.preprocess import to_single_line

        image = to_single_line(image, plate_shape)

        t0 = time.perf_counter()
        try:
            try:
                results = self._model.predict(image)  # PaddleOCR 3.x
            except Exception:
                results = self._model.ocr(image)      # PaddleOCR 2.x
            text, conf, char_confs = self._parse_result(results)
        except Exception as e:
            log.warning("[paddleocr] lỗi predict: %s", e)
            text, conf, char_confs = "", 0.0, []
        time_ms = (time.perf_counter() - t0) * 1000.0

        text = fix_confusions(text)
        return OcrResult(text=text, confidence=conf, char_confidences=char_confs, time_ms=time_ms)

    @staticmethod
    def _parse_result(results) -> tuple[str, float, list[float]]:
        """Parse kết quả PaddleOCR (hỗ trợ cả API 2.x và 3.x)."""
        try:
            first = results[0]
            # API 3.x: Result object (dict-like)
            if isinstance(first, dict) or hasattr(first, "keys"):
                texts = first.get("rec_texts", [])
                scores = first.get("rec_scores", [])
            # API 3.x kiểu khác: list of Result
            elif hasattr(first, "json"):
                data = first.json.get("res", {})
                texts = data.get("rec_texts", [])
                scores = data.get("rec_scores", [])
            else:
                texts, scores = [], []
            # API 2.x: results[0] = [[[box], (text, score)], ...]
            if not texts:
                for item in results:
                    if isinstance(item, (list, tuple)) and item and isinstance(item[0], (list, tuple)):
                        for rec in item:
                            if isinstance(rec, (list, tuple)) and len(rec) >= 2 and isinstance(rec[1], (list, tuple)):
                                texts.append(str(rec[1][0]))
                                scores.append(float(rec[1][1]))
        except Exception:
            texts, scores = [], []

        if not texts:
            return "", 0.0, []

        # Ghép TẤT CẢ dòng theo thứ tự đọc (biển 2 dòng: row1 + row2)
        text = "".join(str(t) for t in texts)
        confs = [float(s) for s in scores] if scores else []
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        # Confidence từng kí tự: xấp xỉ conf trung bình của dòng chứa kí tự đó
        char_confs: list[float] = []
        for t, s in zip(texts, (confs or [avg_conf] * len(texts))):
            char_confs.extend([float(s)] * len(str(t)))
        return text, avg_conf, char_confs

    def unload(self) -> None:
        if hasattr(self, "_model"):
            del self._model
        import gc

        gc.collect()
