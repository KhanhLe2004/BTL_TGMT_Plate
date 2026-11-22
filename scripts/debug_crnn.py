"""Debug CRNN: xem prediction thực tế vs target trên vài mẫu val."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch

from src.data.ocr_labels import read_ocr_labels
from src.ocr.crnn.model import CRNN, CRNNModel
from src.utils.common import load_yaml

cfg = load_yaml("configs/ocr/crnn.yaml")
charset = cfg["charset"]

model = CRNN(charset=charset, hidden=cfg["model"]["hidden"], num_lstm_layers=cfg["model"]["num_lstm_layers"])
ckpt = torch.load("checkpoints/ocr/crnn_best.pth", map_location="cpu", weights_only=True)
model.load_state_dict(ckpt["model"])
model.eval()
print("Loaded epoch:", ckpt["epoch"], "| best_metric:", ckpt.get("best_metric"))

wrapper = CRNNModel.__new__(CRNNModel)
wrapper._model = model
wrapper.charset = charset
wrapper.img_size = (cfg["model"]["img_h"], cfg["model"]["img_w"])
wrapper.device = "cpu"

labels = read_ocr_labels("dataset/ocr_dataset/labels/val.txt")
for img_path, target in labels[:8]:
    from src.utils.common import imread_unicode

    img = imread_unicode(img_path)
    res = wrapper.recognize(img)
    print(f"GT: {target:12} | PRED: {res.text:12} | conf={res.confidence:.3f}")

# Xem phân bố logits trên 1 mẫu
import cv2
import numpy as np
from src.utils.common import resize_pad

img_path, target = labels[0]
img = imread_unicode(img_path)
gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
resized = resize_pad(gray, (32, 128))
tensor = torch.from_numpy(resized.astype(np.float32) / 255.0).sub_(0.5).div_(0.5).unsqueeze(0).unsqueeze(0)
with torch.no_grad():
    logits = model(tensor)  # (T, 1, C)
print("\nLogits shape:", tuple(logits.shape))
probs = torch.softmax(logits[:, 0, :], dim=-1)  # (T, C)
maxp, maxi = probs.max(dim=-1)
print("T token × maxprob:", [(int(i), round(float(p), 2)) for p, i in zip(maxp, maxi)])
print("Args:", maxi.tolist())
