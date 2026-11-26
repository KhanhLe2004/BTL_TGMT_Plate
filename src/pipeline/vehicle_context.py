"""Suy loại phương tiện (ô tô / xe máy) quanh biển số bằng COCO YOLOv8n.

Chỉ dùng cho các ca nhập nhằng (8 ký tự, bố cục 4/4) khi text/shape không
phân biệt được. Model COCO được lazy-load, không ảnh hưởng các ca rõ ràng.
"""
from __future__ import annotations

import os
import threading

import numpy as np

from src.utils.common import PROJECT_ROOT
from src.utils.logger import get_logger

log = get_logger(__name__)

# COCO class ids
_CAR_IDS = {2, 5, 7}   # car, bus, truck
_MOTO_IDS = {3}        # motorcycle
_MIN_CONF = 0.35       # tránh override bởi detection yếu
_LOCK = threading.Lock()
_CTX = None


class _VehicleContext:
    def __init__(self) -> None:
        from ultralytics import YOLO

        weights = PROJECT_ROOT / "yolov8n.pt"
        self.model = YOLO(str(weights) if weights.exists() else "yolov8n.pt")
        try:
            import torch

            self.device = 0 if torch.cuda.is_available() else "cpu"
        except Exception:
            self.device = "cpu"

    def infer(self, image: np.ndarray, plate_box) -> tuple[str, float] | None:
        if image is None or image.size == 0:
            return None
        try:
            results = self.model.predict(
                image,
                conf=0.20,
                classes=sorted(_CAR_IDS | _MOTO_IDS),
                verbose=False,
                device=self.device,
            )
        except Exception as e:
            log.warning("vehicle context lỗi: %s", e)
            return None
        if not results or results[0].boxes is None:
            return None

        px = (float(plate_box.x1) + float(plate_box.x2)) / 2.0
        py = (float(plate_box.y1) + float(plate_box.y2)) / 2.0
        best: tuple[float, float, str] | None = None
        for b in results[0].boxes:
            xyxy = b.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = (float(v) for v in xyxy)
            # Nới nhẹ box xe để chứa biển ở sát mép.
            mx, my = 0.05 * (x2 - x1), 0.05 * (y2 - y1)
            if not (x1 - mx <= px <= x2 + mx and y1 - my <= py <= y2 + my):
                continue
            cls = int(b.cls[0])
            conf = float(b.conf[0])
            if conf < _MIN_CONF:
                continue
            kind = "car" if cls in _CAR_IDS else "moto" if cls in _MOTO_IDS else None
            if kind is None:
                continue
            area = max(1.0, (x2 - x1) * (y2 - y1))
            # Ưu tiên box nhỏ nhất chứa tâm biển (xe sát biển nhất), rồi conf.
            candidate = (area, -conf, kind)
            if best is None or candidate < best:
                best = candidate
        if best is None:
            return None
        return best[2], -best[1]


def infer_vehicle_type(
    image: np.ndarray,
    plate_box,
    plate_color: str | None = None,
) -> str | None:
    """Trả 'car'/'moto' nếu đủ chắc; None nếu không.

    Thứ tự: COCO vehicle context → màu biển (vàng/xanh/đỏ thiên về ô tô).
    """
    if os.getenv("VEHICLE_CONTEXT", "1") == "0":
        return None
    global _CTX
    try:
        if _CTX is None:
            with _LOCK:
                if _CTX is None:
                    _CTX = _VehicleContext()
        got = _CTX.infer(image, plate_box)
    except Exception as e:
        log.warning("vehicle context init lỗi: %s", e)
        got = None
    if got is not None:
        return got[0]
    # Fallback màu: vàng (kinh doanh), xanh (cơ quan), đỏ (quân đội) thường là ô tô.
    if plate_color in {"yellow", "blue", "red"}:
        return "car"
    return None
