"""POST /api/compare — chạy tất cả tổ hợp detector×OCR (tối đa 3×3) trên 1 ảnh."""
from __future__ import annotations

import uuid

import cv2
import numpy as np
from fastapi import APIRouter, File, HTTPException, UploadFile

from api.config import WEB_OUTPUT_DIR
from api.routers.predict import _read_image
from api.schemas import CompareResponse
from api.services.inference import plates_to_dicts
from src.pipeline.end_to_end import annotate_result, run_pipeline
from src.utils.common import imwrite_unicode
from src.utils.pipeline_viz import create_compare_grid

router = APIRouter(tags=["compare"])


@router.post("/api/compare", response_model=CompareResponse)
def compare(file: UploadFile = File(...)) -> dict:
    image = _read_image(file)

    from api.services.model_manager import model_manager

    detectors = [d["name"] for d in model_manager.available_detectors() if d["ready"]]
    ocrs = [o["name"] for o in model_manager.available_ocrs() if o["ready"]]
    if not detectors or not ocrs:
        raise HTTPException(status_code=409, detail="Chưa có checkpoint sẵn sàng — train mô hình trước")

    combinations = []
    grid_items = []
    request_id = uuid.uuid4().hex[:12]

    for dname in detectors:
        det = model_manager.get_detector(dname)
        for oname in ocrs:
            ocr = model_manager.get_ocr(oname)
            result = run_pipeline(image, det, ocr)
            annotated = annotate_result(result)
            combinations.append(
                {
                    "detector": dname,
                    "ocr": oname,
                    "plates": plates_to_dicts(result),
                    "total_time_ms": round(result.total_time_ms, 2),
                }
            )
            # Đánh giá đúng/sai: ít nhất 1 biển hợp lệ định dạng VN
            correct = any(p.plate.is_valid for p in result.plates) if result.plates else False
            grid_items.append((f"{dname}\n+ {oname}", annotated, correct))

    grid_path = WEB_OUTPUT_DIR / f"{request_id}_compare_grid.png"
    create_compare_grid(grid_items, str(grid_path), cols=len(ocrs))

    return {
        "request_id": request_id,
        "filename": file.filename or "unknown.jpg",
        "combinations": combinations,
        "grid_image": f"/results/web/{grid_path.name}",
    }
