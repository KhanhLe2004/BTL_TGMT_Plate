"""Test fallback màu của vehicle context (không load COCO model)."""
import numpy as np

import src.pipeline.vehicle_context as vc


class _NoVehicle:
    def infer(self, image, plate_box):
        return None


def test_color_fallback_yellow_is_car(monkeypatch):
    monkeypatch.setattr(vc, "_CTX", _NoVehicle())
    img = np.zeros((20, 20, 3), dtype=np.uint8)
    assert vc.infer_vehicle_type(img, None, "yellow") == "car"


def test_color_fallback_white_is_unknown(monkeypatch):
    monkeypatch.setattr(vc, "_CTX", _NoVehicle())
    img = np.zeros((20, 20, 3), dtype=np.uint8)
    assert vc.infer_vehicle_type(img, None, "white") is None
