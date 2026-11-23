"""PaddleOCR — BASELINE (zero-shot, không train).

Dùng pretrained tiếng Việt của PaddleOCR để đọc crop biển số.
PaddleOCR tự detect nhiều dòng; pipeline chỉ deskew, không ép 1 dòng.
PaddlePaddle trên Windows chạy CPU.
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

        kwargs: dict = {
            "lang": "vi",
            "use_textline_orientation": False,
            # Tắt doc orientation/unwarping: trên crop biển nhỏ, các model này
            # có thể tự xoay/uwarp sai và làm đổi hẳn kết quả OCR.
            "use_doc_orientation_classify": False,
            "use_doc_unwarping": False,
        }
        # Cho phép ghi đè model name qua config (PP-OCRv4 mobile)
        cfg_path = Path(self.config_path)
        if cfg_path.exists():
            from src.utils.common import load_yaml

            cfg = load_yaml(cfg_path)
            kwargs.update(cfg.get("paddleocr", {}))
        try:
            self._model = PaddleOCR(**kwargs)
        except TypeError:
            # Fallback cho phiên bản paddleocr khác chưa hỗ trợ các cờ mới.
            for key in (
                "use_textline_orientation",
                "use_doc_orientation_classify",
                "use_doc_unwarping",
            ):
                kwargs.pop(key, None)
            self._model = PaddleOCR(**kwargs)
        log.info("[paddleocr] Đã nạp PaddleOCR pretrained tiếng Việt (zero-shot)")

    def recognize(self, image: np.ndarray, plate_shape: str | None = None) -> OcrResult:
        if not hasattr(self, "_model"):
            self.load()

        # PaddleOCR có detector dòng riêng: giữ nguyên ảnh 2 dòng sau khi
        # deskew, KHÔNG ép thành 1 dòng (ép sẽ làm mất dòng trên).
        from src.ocr.preprocess import deskew_plate, upscale_for_ocr

        image = deskew_plate(image)
        # Ảnh crop nhỏ (biển ở xa) làm PaddleOCR không detect được dòng;
        # phóng to trước khi đưa vào pipeline OCR.
        image = upscale_for_ocr(image, min_side=480, min_scale=2.0, max_scale=4.0)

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
    def _line_top_y(box) -> float:
        """Lấy y-top của box/polygon PaddleOCR để sort dòng trên → dưới."""
        try:
            arr = np.asarray(box, dtype=float)
            if arr.ndim == 1 and arr.size >= 4:
                return float(arr[1])          # [x1, y1, x2, y2]
            if arr.ndim == 2 and arr.shape[1] >= 2:
                return float(np.min(arr[:, 1]))  # polygon 4×2
        except Exception:
            pass
        return 0.0

    @classmethod
    def _parse_result(cls, results) -> tuple[str, float, list[float]]:
        """Parse kết quả PaddleOCR (hỗ trợ cả API 2.x và 3.x)."""
        try:
            first = results[0]
            texts, scores, boxes = [], [], []
            # API 3.x: Result object (dict-like)
            if isinstance(first, dict) or hasattr(first, "keys"):
                texts = list(first.get("rec_texts", []))
                scores = list(first.get("rec_scores", []))
                raw_boxes = first.get("rec_boxes")
                if raw_boxes is None or len(raw_boxes) == 0:
                    raw_boxes = first.get("rec_polys", [])
                boxes = list(raw_boxes) if raw_boxes is not None else []
            # API 3.x kiểu khác: Result có .json
            elif hasattr(first, "json"):
                data = first.json.get("res", {})
                texts = list(data.get("rec_texts", []))
                scores = list(data.get("rec_scores", []))
                raw_boxes = data.get("rec_boxes")
                if raw_boxes is None or len(raw_boxes) == 0:
                    raw_boxes = data.get("rec_polys", [])
                boxes = list(raw_boxes) if raw_boxes is not None else []
            # API 2.x: results[0] = [[[box], (text, score)], ...]
            if not texts:
                for item in results:
                    if isinstance(item, (list, tuple)) and item and isinstance(item[0], (list, tuple)):
                        for rec in item:
                            if isinstance(rec, (list, tuple)) and len(rec) >= 2 and isinstance(rec[1], (list, tuple)):
                                texts.append(str(rec[1][0]))
                                scores.append(float(rec[1][1]))
                                boxes.append(rec[0] if rec and isinstance(rec[0], (list, tuple, np.ndarray)) else None)
        except Exception:
            texts, scores, boxes = [], [], []

        if not texts:
            return "", 0.0, []

        # Bỏ dòng confidence thấp; sort dòng trên → dưới (Paddle có thể trả
        # dòng dưới trước, làm ghép sai thứ tự).
        confs = [float(s) for s in scores] if scores else [1.0] * len(texts)
        items = []
        for i, (t, s) in enumerate(zip(texts, confs)):
            text = str(t)
            if float(s) < 0.25:
                continue
            # Bỏ logo/chữ không chứa số (HONDA, YAMAHA...) — dòng biển số
            # luôn có ít nhất một chữ số.
            if not any(ch.isdigit() for ch in text):
                continue
            box = boxes[i] if i < len(boxes) else None
            items.append((cls._line_top_y(box), text, float(s)))
        if not items:
            return "", 0.0, []

        if any(box is not None for box in boxes):
            items.sort(key=lambda x: x[0])

        text = "".join(t for _, t, _ in items)
        pair_confs = [s for _, _, s in items]
        avg_conf = sum(pair_confs) / len(pair_confs)
        char_confs: list[float] = []
        for _, t, s in items:
            char_confs.extend([s] * len(t))
        return text, avg_conf, char_confs

    def unload(self) -> None:
        if hasattr(self, "_model"):
            del self._model
        import gc

        gc.collect()
