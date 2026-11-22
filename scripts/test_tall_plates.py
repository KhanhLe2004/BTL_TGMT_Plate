"""Kiểm chứng: các box 'cao' (biển ô tô 2 dòng) phải phân loại đúng là o_to."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.detection.yolov11s.model import YOLOv11sDetector
from src.ocr.postprocess import shape_from_ratio
from src.ocr.vietocr.model import VietOCRModel
from src.pipeline.end_to_end import run_pipeline
from src.utils.common import PROJECT_ROOT, imread_unicode

TEST_IMG = PROJECT_ROOT / "dataset" / "detection_dataset" / "images" / "test"
TEST_LBL = PROJECT_ROOT / "dataset" / "detection_dataset" / "labels" / "test"

# Tìm ảnh có box cao (w/h < 0.9) trong label test
tall_images = []
for lbl in TEST_LBL.glob("*.txt"):
    with open(lbl, encoding="utf-8") as f:
        for line in f:
            p = line.split()
            if len(p) >= 5:
                w, h = float(p[3]), float(p[4])
                if w / max(h, 1e-9) < 0.9:
                    tall_images.append(lbl.stem)
                    break
tall_images = sorted(set(tall_images))
print(f"Ảnh test có box cao (2 dòng ô tô): {len(tall_images)}")

det = YOLOv11sDetector("checkpoints/detection/yolov11s_best.pt")
ocr = VietOCRModel("checkpoints/ocr/vietocr_best.pth")

for stem in tall_images[:5]:
    img_path = TEST_IMG / f"{stem}.jpg"
    if not img_path.exists():
        continue
    img = imread_unicode(img_path)
    res = run_pipeline(img, det, ocr)
    print(f"\n{stem}: {len(res.plates)} biển")
    for p in res.plates:
        ratio = p.box.width / max(p.box.height, 1e-9)
        print(f"  box w/h={ratio:.2f} ({shape_from_ratio(ratio)}) → '{p.raw_text}' → {p.plate.formatted} | {p.plate.plate_type}")

det.unload()
ocr.unload()
