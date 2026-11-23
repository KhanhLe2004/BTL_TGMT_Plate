"""POST /api/predict — nhận diện biển số từ 1 ảnh upload."""
from __future__ import annotations

from fastapi import APIRouter, File, Form, HTTPException, UploadFile

from api.database import insert_prediction
from api.schemas import PredictResponse
from api.services.inference import predict_image
from api.services.uploads import read_image_upload

router = APIRouter(tags=["predict"])


def _read_image(file: UploadFile):
    return read_image_upload(file)


@router.post("/api/predict", response_model=PredictResponse)
def predict(
    file: UploadFile = File(..., description="ảnh chứa biển số"),
    detector: str = Form("yolov8n"),
    ocr: str = Form("crnn"),
) -> dict:
    image = _read_image(file)

    try:
        response, _ = predict_image(image, detector, ocr)
    except FileNotFoundError as e:
        raise HTTPException(status_code=409, detail=str(e))
    except KeyError as e:
        raise HTTPException(status_code=400, detail=str(e))

    insert_prediction(
        filename=file.filename or "unknown.jpg",
        detector=detector,
        ocr=ocr,
        plates=response["plates"],
        total_time_ms=response["total_time_ms"],
        annotated_image=response["annotated_image"],
    )
    return response
