"""POST /api/batch — xử lý nhiều ảnh (file zip) với 1 tổ hợp detector+OCR."""
from __future__ import annotations

import uuid

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from api.schemas import BatchResponse
from api.services.inference import predict_image
from api.services.uploads import read_zip_image, read_zip_upload

router = APIRouter(tags=["batch"])


@router.post("/api/batch", response_model=BatchResponse)
def batch_predict(
    file: UploadFile = File(..., description="file zip chứa nhiều ảnh"),
    detector: str = Form("yolov8n"),
    ocr: str = Form("crnn"),
) -> dict:
    zf, infos = read_zip_upload(file)

    results = []
    for info in infos:
        try:
            img = read_zip_image(zf, info)
        except HTTPException:
            raise
        except Exception:
            continue
        try:
            response, _ = predict_image(img, detector, ocr)
        except (FileNotFoundError, KeyError) as e:
            raise HTTPException(status_code=409, detail=str(e))
        # Giữ tên file gốc trong zip; tránh bị response["filename"] ghi đè.
        results.append({**response, "filename": info.filename})

    return {
        "request_id": uuid.uuid4().hex[:12],
        "detector": detector,
        "ocr": ocr,
        "n_images": len(results),
        "n_total": len(infos),
        "results": results,
    }
