"""GET /api/models — danh sách mô hình sẵn sàng."""
from __future__ import annotations

from fastapi import APIRouter

from api.services.model_manager import model_manager

router = APIRouter(tags=["models"])


@router.get("/api/models")
def list_models() -> dict:
    return {
        "detectors": model_manager.available_detectors(),
        "ocr": model_manager.available_ocrs(),
    }
