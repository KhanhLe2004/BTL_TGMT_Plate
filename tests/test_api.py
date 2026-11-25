"""Test API FastAPI (không cần model đã train)."""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fastapi.testclient import TestClient

from api.config import DETECTOR_REGISTRY
from api.database import init_db
from api.main import app

init_db()
client = TestClient(app)


@pytest.fixture(scope="module")
def sample_image_bytes() -> bytes:
    img = np.full((100, 200, 3), 128, dtype=np.uint8)
    ok, buf = cv2.imencode(".jpg", img)
    assert ok
    return buf.tobytes()


def test_root():
    r = client.get("/")
    assert r.status_code == 200
    assert "endpoints" in r.json()


def test_models():
    r = client.get("/api/models")
    assert r.status_code == 200
    data = r.json()
    assert {"yolov8n", "yolov11s", "retinanet"} <= {d["name"] for d in data["detectors"]}
    assert {"paddleocr", "crnn", "vietocr", "parseq"} <= {o["name"] for o in data["ocr"]}


def test_predict_invalid_detector(sample_image_bytes):
    r = client.post(
        "/api/predict",
        files={"file": ("test.jpg", sample_image_bytes, "image/jpeg")},
        data={"detector": "not_exist", "ocr": "crnn"},
    )
    assert r.status_code == 400


@pytest.mark.skipif(
    DETECTOR_REGISTRY["yolov8n"]["weights"].exists(),
    reason="checkpoint yolov8n đã có — bỏ qua test trạng thái chưa train",
)
def test_predict_no_checkpoint(sample_image_bytes):
    r = client.post(
        "/api/predict",
        files={"file": ("test.jpg", sample_image_bytes, "image/jpeg")},
        data={"detector": "yolov8n", "ocr": "crnn"},
    )
    assert r.status_code == 409


def test_samples():
    r = client.get("/api/samples")
    assert r.status_code == 200
    assert "pipeline" in r.json()


def test_history():
    r = client.get("/api/history")
    assert r.status_code == 200
    assert isinstance(r.json(), list)
