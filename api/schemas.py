"""Pydantic schemas cho API."""
from __future__ import annotations

from pydantic import BaseModel, Field


class PlateResult(BaseModel):
    bbox: list[float] = Field(description="[x1, y1, x2, y2] pixel trên ảnh gốc")
    raw_text: str
    plate_text: str = Field(description="biển số đã chuẩn hoá (vd: 29N1-925.11)")
    plate_type: str = Field(description="o_to / xe_may / xe_may_dien / quan_doi / ngoai_giao / unknown")
    is_valid: bool
    confidence: float = Field(description="confidence trung bình OCR")
    char_confidences: list[float] = []
    detect_confidence: float = 1.0
    crop_image: str | None = Field(default=None, description="URL ảnh crop của biển số")
    plate_color: str = Field(default="unknown", description="white/yellow/blue/red/unknown")
    plate_color_label: str = Field(default="", description="nhãn tiếng Việt của màu biển")
    plate_color_note: str = Field(default="", description="ghi chú (vd: biển trắng bị ố vàng)")
    vehicle_type: str | None = Field(default=None, description="trường dự phòng cho API")
    ocr_skipped: bool = Field(
        default=False,
        description="biển bị cắt/nửa biển: giữ crop nhưng bỏ OCR, plate_text để rỗng",
    )
    ocr_orientation: int = Field(default=0, description="0/90/180/270 orientation TTA chọn")
    ocr_deskew_angle: float = Field(default=0.0, description="góc deskew đã áp dụng")
    note: str = Field(default="", description="ghi chú biển số (sửa OCR, nhập nhằng...)")


class PredictResponse(BaseModel):
    request_id: str
    detector: str
    ocr: str
    filename: str
    image_width: int
    image_height: int
    plates: list[PlateResult]
    detect_time_ms: float
    ocr_time_ms: float
    total_time_ms: float
    annotated_image: str = Field(description="URL ảnh kết quả (đã vẽ box + text)")
    original_image: str | None = Field(default=None, description="URL ảnh gốc (chưa vẽ)")


class CombinationResult(BaseModel):
    detector: str
    ocr: str
    plates: list[PlateResult]
    total_time_ms: float
    error: str | None = None


class CompareResponse(BaseModel):
    request_id: str
    filename: str
    combinations: list[CombinationResult]
    grid_image: str


class HistoryRecord(BaseModel):
    id: int
    timestamp: str
    filename: str
    detector: str
    ocr: str
    plates_json: str
    total_time_ms: float
    annotated_image: str


class BatchResponse(BaseModel):
    request_id: str
    detector: str
    ocr: str
    n_images: int
    n_total: int = 0
    results: list[dict]
