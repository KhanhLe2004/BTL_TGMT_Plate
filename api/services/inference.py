"""Chạy pipeline nhận diện + lưu ảnh kết quả cho API."""
from __future__ import annotations

import uuid

import numpy as np

from api.config import WEB_OUTPUT_DIR
from src.pipeline.end_to_end import annotate_result, run_pipeline
from src.utils.common import imwrite_unicode
from src.utils.logger import get_logger

log = get_logger(__name__)


def plates_to_dicts(result) -> list[dict]:
    """Chuyển PlatePrediction → dict JSON."""
    out = []
    for p in result.plates:
        out.append(
            {
                "bbox": [round(v, 1) for v in p.box.xyxy],
                "raw_text": p.raw_text,
                "plate_text": p.plate.formatted,
                "plate_type": p.plate.plate_type,
                "is_valid": p.plate.is_valid,
                "confidence": round(p.ocr_confidence, 4),
                "char_confidences": [round(c, 4) for c in p.char_confidences],
                "detect_confidence": round(p.detect_confidence, 4),
                "vehicle_type": p.vehicle_type,
                "ocr_skipped": bool(p.ocr_skipped),
                "ocr_orientation": int(p.ocr_orientation),
                "ocr_deskew_angle": round(float(p.ocr_deskew_angle), 2),
                "plate_color": p.plate_color.color,
                "plate_color_label": p.plate_color.label,
                "plate_color_note": p.plate_color.note,
                "note": p.plate.note,
            }
        )
    return out


def predict_image(image: np.ndarray, detector_name: str, ocr_name: str) -> tuple[dict, np.ndarray]:
    """Chạy pipeline, lưu ảnh annotated + ảnh crop từng biển, trả (response_json, annotated_img)."""
    from api.services.model_manager import model_manager

    with model_manager.inference_lock:
        detector = model_manager.get_detector(detector_name)
        ocr = model_manager.get_ocr(ocr_name)
        result = run_pipeline(
            image, detector, ocr, vehicle_context=True, quality_gate=True
        )
    annotated = annotate_result(result)

    request_id = uuid.uuid4().hex[:12]
    filename = f"{request_id}_{detector_name}_{ocr_name}.jpg"
    out_path = WEB_OUTPUT_DIR / filename
    imwrite_unicode(out_path, annotated)

    # Ảnh gốc (không vẽ) để frontend overlay box SVG mà không bị vẽ 2 lần.
    original_name = f"{request_id}_original.jpg"
    imwrite_unicode(WEB_OUTPUT_DIR / original_name, image)

    # Lưu ảnh CROP từng biển để hiển thị chi tiết trên web
    plates = plates_to_dicts(result)
    for i, (p, d) in enumerate(zip(result.plates, plates)):
        if p.crop is not None and getattr(p.crop, "size", 0) > 0:
            crop_name = f"{request_id}_plate{i}.jpg"
            imwrite_unicode(WEB_OUTPUT_DIR / crop_name, p.crop)
            d["crop_image"] = f"/results/web/{crop_name}"

    h, w = image.shape[:2]
    response = {
        "request_id": request_id,
        "detector": detector_name,
        "ocr": ocr_name,
        "filename": filename,
        "image_width": w,
        "image_height": h,
        "plates": plates,
        "detect_time_ms": round(result.detect_time_ms, 2),
        "ocr_time_ms": round(result.ocr_time_ms, 2),
        "total_time_ms": round(result.total_time_ms, 2),
        "annotated_image": f"/results/web/{filename}",
        "original_image": f"/results/web/{original_name}",
    }
    return response, annotated
