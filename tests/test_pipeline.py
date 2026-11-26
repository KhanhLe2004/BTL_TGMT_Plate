"""Test pipeline end-to-end với detector/OCR giả lập."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detection.base import BaseDetector, Box
from src.ocr.base import BaseOCR, OcrResult
from src.pipeline.end_to_end import annotate_result, crop_plate, preprocess_crop, run_pipeline


class FakeDetector(BaseDetector):
    name = "fake"

    def __init__(self):
        super().__init__(weights_path="fake")

    def load(self):
        pass

    def detect(self, image, conf_thresh=0.25):
        return [Box(10, 20, 200, 60, confidence=0.95)]

    def unload(self):
        pass


class FakeOCR(BaseOCR):
    name = "fake"

    def __init__(self):
        super().__init__(weights_path="fake")

    def load(self):
        pass

    def recognize(self, image, plate_shape=None):
        return OcrResult(text="29N192511", confidence=0.9, char_confidences=[0.9] * 9)

    def unload(self):
        pass


@pytest.fixture
def image():
    return np.full((400, 600, 3), 120, dtype=np.uint8)


def test_crop_plate(image):
    crop = crop_plate(image, Box(100, 100, 300, 140))
    assert crop.shape[0] > 0 and crop.shape[1] > 0


def test_preprocess_crop(image):
    crop = crop_plate(image, Box(100, 100, 300, 140))
    pre = preprocess_crop(crop)
    assert pre.shape[0] == 32 and pre.shape[1] == 128


def test_run_pipeline(image):
    result = run_pipeline(image, FakeDetector(), FakeOCR(), quality_gate=False)
    assert len(result.plates) == 1
    p = result.plates[0]
    assert p.raw_text == "29N192511"
    assert p.plate.formatted == "29-N1-925.11"
    assert p.plate.plate_type == "xe_may"
    assert p.plate.is_valid
    assert result.total_time_ms > 0


def test_quality_gate_skips_ocr(image, monkeypatch):
    """Crop bị gate xấu: giữ box, không gọi OCR, text rỗng."""
    calls = {"recognize": 0, "oriented": 0}

    class CountingOCR(FakeOCR):
        def recognize(self, image, plate_shape=None):
            calls["recognize"] += 1
            return super().recognize(image, plate_shape)

        def recognize_oriented(self, image, plate_shape=None):
            calls["oriented"] += 1
            return super().recognize_oriented(image, plate_shape)

    monkeypatch.setattr("src.pipeline.end_to_end.is_bad_crop", lambda crop: True)
    result = run_pipeline(image, FakeDetector(), CountingOCR())

    assert calls == {"recognize": 0, "oriented": 0}
    assert len(result.plates) == 1
    p = result.plates[0]
    assert p.ocr_skipped
    assert p.box.width > 0 and p.box.height > 0  # vẫn giữ box
    assert p.raw_text == ""
    assert p.plate.cleaned == "" and p.plate.formatted == ""
    assert not p.plate.is_valid
    assert p.ocr_confidence == 0.0


def test_annotate_result(image):
    result = run_pipeline(image, FakeDetector(), FakeOCR(), quality_gate=False)
    annotated = annotate_result(result)
    assert annotated.shape == image.shape


class FakeDetectorDup(FakeDetector):
    """Trả 2 box trùng gần nhau — phải bị dedup."""

    def detect(self, image, conf_thresh=0.25):
        return [
            Box(10, 20, 200, 60, confidence=0.95),
            Box(12, 22, 198, 58, confidence=0.80),
        ]


def test_dedup_boxes_pipeline(image):
    result = run_pipeline(image, FakeDetectorDup(), FakeOCR(), quality_gate=False)
    assert len(result.plates) == 1  # box trùng bị loại
