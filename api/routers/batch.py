"""POST /api/batch — xử lý nhiều ảnh (file zip) với 1 tổ hợp detector+OCR."""
from __future__ import annotations

import io
import uuid
import zipfile

import cv2
import numpy as np
from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from api.schemas import BatchResponse
from api.services.inference import predict_image

router = APIRouter(tags=["batch"])


@router.post("/api/batch", response_model=BatchResponse)
def batch_predict(
    file: UploadFile = File(..., description="file zip chứa nhiều ảnh"),
    detector: str = Form("yolov8n"),
    ocr: str = Form("crnn"),
) -> dict:
    try:
        zf = zipfile.ZipFile(io.BytesIO(file.file.read()))
    except zipfile.BadZipFile:
        raise HTTPException(status_code=400, detail="File không phải zip hợp lệ")

    results = []
    for name in zf.namelist():
        if not name.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        data = np.frombuffer(zf.read(name), dtype=np.uint8)
        img = cv2.imdecode(data, cv2.IMREAD_COLOR)
        if img is None:
            continue
        try:
            response, _ = predict_image(img, detector, ocr)
        except (FileNotFoundError, KeyError) as e:
            raise HTTPException(status_code=409, detail=str(e))
        results.append({"filename": name, **response})

    return {
        "request_id": uuid.uuid4().hex[:12],
        "detector": detector,
        "ocr": ocr,
        "n_images": len(results),
        "results": results,
    }
