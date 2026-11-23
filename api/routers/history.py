"""GET/DELETE /api/history — lịch sử dự đoán."""
from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from api.database import delete_prediction, list_predictions
from api.schemas import HistoryRecord

router = APIRouter(tags=["history"])


@router.get("/api/history", response_model=list[HistoryRecord])
def history(
    limit: int = Query(100, ge=1, le=500),
    offset: int = Query(0, ge=0),
    detector: str | None = None,
    ocr: str | None = None,
) -> list[dict]:
    return list_predictions(limit=limit, offset=offset, detector=detector, ocr=ocr)


@router.delete("/api/history/{pid}")
def delete(pid: int) -> dict:
    if not delete_prediction(pid):
        raise HTTPException(status_code=404, detail="Không tìm thấy bản ghi")
    return {"deleted": pid}
