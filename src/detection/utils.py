"""Hàm tiện ích dùng chung cho các detector."""
from __future__ import annotations

import numpy as np

from .base import Box


def nms(boxes: list[Box], iou_thresh: float = 0.5) -> list[Box]:
    """Non-Maximum Suppression trên danh sách Box (theo confidence giảm dần).

    Nếu có torch: dùng torchvision.ops.nms (nhanh hơn). Fallback: numpy thuần.
    """
    if not boxes:
        return []
    try:
        import torch
        from torchvision.ops import nms as tv_nms

        box_t = torch.tensor([b.xyxy for b in boxes], dtype=torch.float32)
        scores = torch.tensor([b.confidence for b in boxes], dtype=torch.float32)
        keep = tv_nms(box_t, scores, iou_thresh).tolist()
        return [boxes[i] for i in keep]
    except Exception:
        pass

    # Fallback numpy
    order = sorted(range(len(boxes)), key=lambda i: boxes[i].confidence, reverse=True)
    kept: list[Box] = []
    suppressed = [False] * len(boxes)
    for i in order:
        if suppressed[i]:
            continue
        kept.append(boxes[i])
        for j in order:
            if suppressed[j] or j == i:
                continue
            if _iou(boxes[i], boxes[j]) > iou_thresh:
                suppressed[j] = True
    return kept


def _iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = a.xyxy
    bx1, by1, bx2, by2 = b.xyxy
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = a.area + b.area - inter
    return inter / union if union > 0 else 0.0


def filter_small(boxes: list[Box], min_w: int = 8, min_h: int = 8) -> list[Box]:
    """Loại box quá nhỏ (nhiễu)."""
    return [b for b in boxes if b.width >= min_w and b.height >= min_h]


def filter_inside(boxes: list[Box], img_h: int, img_w: int, margin: float = 0.0) -> list[Box]:
    """Loại box lệch hẳn ra ngoài ảnh."""
    out = []
    for b in boxes:
        if b.x2 <= margin or b.y2 <= margin or b.x1 >= img_w - margin or b.y1 >= img_h - margin:
            continue
        out.append(b.clip(img_w, img_h))
    return out


def sort_boxes(boxes: list[Box], mode: str = "left2right") -> list[Box]:
    """Sắp xếp box: left2right (theo x1) hoặc top2bottom (theo y1)."""
    if mode == "top2bottom":
        return sorted(boxes, key=lambda b: (b.y1, b.x1))
    return sorted(boxes, key=lambda b: (b.x1, b.y1))


def letterbox_box_to_original(box: Box, scale: float, pad_w: int, pad_h: int) -> Box:
    """Chuyển box từ không gian letterbox về ảnh gốc."""
    return Box(
        (box.x1 - pad_w) / scale,
        (box.y1 - pad_h) / scale,
        (box.x2 - pad_w) / scale,
        (box.y2 - pad_h) / scale,
        box.confidence,
        box.cls_id,
    )


def xywhn2xyxy(label_line: str, img_w: int, img_h: int) -> Box:
    """Chuyển 1 dòng nhãn YOLO (`cls xc yc w h` chuẩn hoá) → Box pixel."""
    parts = label_line.split()
    cls_id = int(float(parts[0]))
    xc, yc, w, h = (float(v) for v in parts[1:5])
    x1 = (xc - w / 2) * img_w
    y1 = (yc - h / 2) * img_h
    x2 = (xc + w / 2) * img_w
    y2 = (yc + h / 2) * img_h
    return Box(x1, y1, x2, y2, confidence=1.0, cls_id=cls_id)
