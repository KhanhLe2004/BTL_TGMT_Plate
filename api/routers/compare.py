"""POST /api/compare - chạy tất cả tổ hợp detector×OCR sẵn sàng trên 1 ảnh."""
from __future__ import annotations

import time
import uuid

from fastapi import APIRouter, File, HTTPException, UploadFile

from api.config import WEB_OUTPUT_DIR
from api.routers.predict import _read_image
from api.schemas import CompareResponse
from api.services.inference import plates_to_dicts
from src.pipeline.end_to_end import annotate_result, run_pipeline
from src.utils.pipeline_viz import create_compare_grid

router = APIRouter(tags=["compare"])


@router.post("/api/compare", response_model=CompareResponse)
def compare(file: UploadFile = File(...), include_paddleocr: bool = False) -> dict:
    image = _read_image(file)

    from api.services.model_manager import model_manager

    detectors = [d["name"] for d in model_manager.available_detectors() if d["ready"]]
    ocrs = [
        o["name"]
        for o in model_manager.available_ocrs()
        if o["ready"] and (include_paddleocr or o["name"] != "paddleocr")
    ]
    if not detectors or not ocrs:
        raise HTTPException(status_code=409, detail="Chưa có checkpoint sẵn sàng — train mô hình trước")

    combinations = []
    grid_items = []
    request_id = uuid.uuid4().hex[:12]

    with model_manager.inference_lock:
        for dname in detectors:
            try:
                det = model_manager.get_detector(dname)
                t0 = time.perf_counter()
                boxes = det.detect(image)
                detect_ms = (time.perf_counter() - t0) * 1000.0
            except Exception as e:
                for oname in ocrs:
                    combinations.append(
                        {"detector": dname, "ocr": oname, "plates": [], "total_time_ms": 0.0,
                         "error": str(e)}
                    )
                continue
            for oname in ocrs:
                try:
                    ocr = model_manager.get_ocr(oname)
                    # Detect 1 lần cho cả detector, tái dùng box cho mọi OCR.
                    result = run_pipeline(
                        image, det, ocr, boxes=boxes, detect_ms=detect_ms
                    )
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
                except Exception as e:
                    # Một tổ hợp lỗi (OOM/import) không làm mất toàn bộ 9 kết quả.
                    combinations.append(
                        {"detector": dname, "ocr": oname, "plates": [], "total_time_ms": 0.0,
                         "error": str(e)}
                    )

    if not grid_items:
        raise HTTPException(status_code=503, detail="Không tổ hợp nào chạy được — kiểm tra checkpoint/log")

    grid_path = WEB_OUTPUT_DIR / f"{request_id}_compare_grid.png"
    create_compare_grid(grid_items, str(grid_path), cols=len(ocrs))

    return {
        "request_id": request_id,
        "filename": file.filename or "unknown.jpg",
        "combinations": combinations,
        "grid_image": f"/results/web/{grid_path.name}",
    }
