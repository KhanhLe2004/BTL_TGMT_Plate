"""Pipeline end-to-end nhận diện biển số:

    ảnh gốc → detector → [crop biển số] → tiền xử lý → OCR → postprocess (định dạng VN)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from src.detection.base import BaseDetector, Box
from src.ocr.base import BaseOCR, OcrResult
from src.ocr.plate_color import PlateColorInfo, classify_plate_color
from src.ocr.postprocess import (
    PLATE_TYPE_UNKNOWN,
    PlateInfo,
    normalize_raw,
    parse_plate,
    repair_plate_text,
    repair_shape_conflict,
)
from src.ocr.preprocess import count_row_chars, shape_from_crop


@dataclass
class PlatePrediction:
    """Kết quả nhận diện 1 biển số trong ảnh."""

    box: Box                      # vị trí trên ảnh gốc
    raw_text: str                 # chuỗi thô OCR đọc được
    plate: PlateInfo              # sau chuẩn hoá (định dạng + loại xe)
    ocr_confidence: float         # confidence trung bình
    char_confidences: list[float] = field(default_factory=list)
    detect_confidence: float = 1.0
    crop: np.ndarray | None = None  # ảnh crop (BGR), phục vụ visualize
    plate_color: PlateColorInfo = field(default_factory=PlateColorInfo)  # màu nền biển
    vehicle_type: str | None = None  # bộ phân xử phụ demo (không dùng trong pipeline 6 mô hình)
    ocr_skipped: bool = False       # biển bị cắt/nửa biển: demo giữ crop nhưng bỏ OCR
    ocr_orientation: int = 0        # 0/90/180/270 do orientation TTA chọn
    ocr_deskew_angle: float = 0.0   # góc deskew đã áp dụng


@dataclass
class PipelineResult:
    """Kết quả toàn pipeline cho 1 ảnh."""

    image: np.ndarray
    plates: list[PlatePrediction] = field(default_factory=list)
    detect_time_ms: float = 0.0
    ocr_time_ms: float = 0.0
    total_time_ms: float = 0.0
    detector_name: str = ""
    ocr_name: str = ""


def preprocess_crop(crop: np.ndarray, target_size: tuple[int, int] = (32, 128)) -> np.ndarray:
    """Tiền xử lý crop biển số trước khi đưa vào OCR.

    Bước: resize giữ tỉ lệ + pad trắng về (H, W). Giữ nguyên màu (RGB/BGR tuỳ model).
    """
    from src.utils.common import resize_pad

    return resize_pad(crop, target_size)


def crop_plate(image: np.ndarray, box: Box, pad_ratio: float = 0.02) -> np.ndarray:
    """Cắt vùng biển số từ ảnh gốc (có giãn nhẹ để không mất mép)."""
    h, w = image.shape[:2]
    pw = int(box.width * pad_ratio)
    ph = int(box.height * pad_ratio)
    x1 = max(0, int(box.x1) - pw)
    y1 = max(0, int(box.y1) - ph)
    x2 = min(w, int(box.x2) + pw)
    y2 = min(h, int(box.y2) + ph)
    return image[y1:y2, x1:x2]


def dedup_boxes(boxes: list[Box], iou_thresh: float = 0.5) -> list[Box]:
    """Loại box trùng lặp (cùng 1 biển bị phát hiện 2 lần).

    Giữ box có confidence cao hơn khi IoU > ngưỡng.
    """
    from src.detection.utils import _iou

    ordered = sorted(boxes, key=lambda b: -b.confidence)
    kept: list[Box] = []
    for b in ordered:
        if all(_iou(b, k) <= iou_thresh for k in kept):
            kept.append(b)
    return kept


def run_pipeline(
    image: np.ndarray,
    detector: BaseDetector,
    ocr: BaseOCR,
    det_conf_thresh: float = 0.25,
    boxes: list[Box] | None = None,
    detect_ms: float = 0.0,
    vehicle_context: bool = False,
    quality_gate: bool = False,
) -> PipelineResult:
    """Chạy toàn bộ pipeline trên 1 ảnh BGR.

    Args:
        image: ảnh BGR gốc
        detector: đã load weights
        ocr: đã load weights
        det_conf_thresh: ngưỡng confidence cho detector
        boxes: box có sẵn (dùng cho compare để detect 1 lần, OCR nhiều model)
        detect_ms: thời gian detect đã đo (nếu boxes có sẵn)
        vehicle_context: bật bộ phân xử phụ ô tô/xe máy cho demo
        quality_gate: bật lọc crop bị cắt/nửa biển cho demo. Khi bật, crop xấu
            vẫn được giữ và trả về nhưng bỏ OCR, `plate.formatted` để rỗng.

    Returns:
        PipelineResult chứa danh sách PlatePrediction.
    """
    import time

    t0 = time.perf_counter()
    if boxes is None:
        boxes = detector.detect(image, conf_thresh=det_conf_thresh)
        detect_ms = (time.perf_counter() - t0) * 1000.0
    # Loại box trùng + box quá nhỏ/rỗng (tránh crop rỗng làm crash OCR)
    from src.detection.utils import filter_small

    boxes = filter_small(dedup_boxes(boxes), min_w=4, min_h=4)

    result = PipelineResult(
        image=image,
        detect_time_ms=detect_ms,
        detector_name=detector.name,
        ocr_name=ocr.name,
    )

    ocr_ms = 0.0
    for box in boxes:
        crop = crop_plate(image, box)
        if crop is None or crop.size == 0:
            continue

        # Demo quality gate: biển bị cắt/nửa biển thì giữ crop nhưng bỏ OCR.
        # Chỉ bật ở API demo; eval/benchmark giữ pipeline 6 mô hình.
        if quality_gate:
            from src.ocr.quality import is_bad_crop

            tq = time.perf_counter()
            skip_ocr = is_bad_crop(crop)
            ocr_ms += (time.perf_counter() - tq) * 1000.0
            if skip_ocr:
                result.plates.append(
                    PlatePrediction(
                        box=box,
                        raw_text="",
                        plate=PlateInfo(
                            raw="",
                            cleaned="",
                            formatted="",
                            plate_type=PLATE_TYPE_UNKNOWN,
                            is_valid=False,
                            note="biển bị cắt/không đủ — bỏ OCR",
                        ),
                        ocr_confidence=0.0,
                        detect_confidence=box.confidence,
                        crop=crop,
                        plate_color=classify_plate_color(crop),
                        ocr_skipped=True,
                    )
                )
                continue

        # Orientation-aware: deskew + 4 hướng (tắt bằng OCR_ORIENTATION=0)
        # Hình dạng biển: cùng helper với dataset/eval (một nguồn duy nhất)
        shape = shape_from_crop(crop)

        t1 = time.perf_counter()
        import os

        if os.getenv("OCR_ORIENTATION", "1") != "0":
            ocr_result: OcrResult = ocr.recognize_oriented(crop, plate_shape=shape)
        else:
            ocr_result = ocr.recognize(crop, plate_shape=shape)
        ocr_ms += (time.perf_counter() - t1) * 1000.0
        shape_used = ocr_result.plate_shape or shape

        # Hint số ký tự dòng trên/dưới (chỉ tin khi tách dòng đủ chắc).
        row_chars = None
        if shape_used != "wide":
            row_chars = count_row_chars(crop)
            if ocr_result.orientation_deg == 180:
                row_chars = (row_chars[1], row_chars[0])
            elif ocr_result.orientation_deg in (90, 270):
                row_chars = None

        # Tự sửa lỗi OCR bằng confidence từng ký tự (P3)
        repaired_text, repair_note = repair_plate_text(ocr_result.text, ocr_result.char_confidences)
        color_info = classify_plate_color(crop)

        # Bộ phân xử phụ cho biển 8 ký tự nhập nhằng ô tô cũ / xe máy cũ.
        # Chỉ bật trong demo API; eval/benchmark giữ pipeline 6 mô hình.
        vehicle_type = None
        if vehicle_context:
            from src.pipeline.vehicle_context import infer_vehicle_type

            cleaned = normalize_raw(repaired_text)
            clear_car = (
                row_chars is not None
                and row_chars[0] <= 3
                and row_chars[1] >= 5
            )
            if len(cleaned) == 8 and shape_used != "wide" and not clear_car:
                vehicle_type = infer_vehicle_type(image, box, color_info.color)

        plate = parse_plate(
            repaired_text,
            plate_shape=shape_used,
            row_chars=row_chars,
            vehicle_type=vehicle_type,
        )

        # Sửa mâu thuẫn hình dạng (biển rộng nhưng đọc thành xe máy 5 số...)
        conflict_text, conflict_note = repair_shape_conflict(
            repaired_text, ocr_result.char_confidences, shape_used, row_chars=row_chars
        )
        if conflict_text != repaired_text:
            plate = parse_plate(
                conflict_text,
                plate_shape=shape_used,
                row_chars=row_chars,
                vehicle_type=vehicle_type,
            )
            repaired_text = conflict_text
            repair_note = "; ".join(n for n in (repair_note, conflict_note) if n)

        if repair_note:
            plate.note = (plate.note + "; " if plate.note else "") + repair_note
        result.plates.append(
            PlatePrediction(
                box=box,
                raw_text=ocr_result.text,
                plate=plate,
                ocr_confidence=ocr_result.confidence,
                char_confidences=ocr_result.char_confidences,
                detect_confidence=box.confidence,
                crop=crop,
                plate_color=color_info,
                vehicle_type=vehicle_type,
                ocr_orientation=ocr_result.orientation_deg,
                ocr_deskew_angle=ocr_result.deskew_angle,
            )
        )

    result.ocr_time_ms = ocr_ms
    result.total_time_ms = detect_ms + ocr_ms
    return result


def annotate_result(result: PipelineResult) -> np.ndarray:
    """Vẽ box + biển số đã đọc lên ảnh gốc."""
    from src.utils.visualize import draw_boxes

    boxes = [p.box.xyxy for p in result.plates]
    texts = [
        p.plate.formatted or ("Bỏ OCR" if p.ocr_skipped else "")
        for p in result.plates
    ]
    confs = [None if p.ocr_skipped else p.ocr_confidence for p in result.plates]
    types = [p.plate.plate_type for p in result.plates]
    return draw_boxes(result.image, boxes, texts=texts, confidences=confs, plate_types=types)
