"""Kiểm tra CNN có bị 'chết' (image-blind) không."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import torch

from src.data.ocr_labels import read_ocr_labels
from src.ocr.crnn.model import CRNN
from src.utils.common import imread_unicode, load_yaml, resize_pad

cfg = load_yaml("configs/ocr/crnn.yaml")
model = CRNN(charset=cfg["charset"], hidden=cfg["model"]["hidden"], num_lstm_layers=cfg["model"]["num_lstm_layers"])
ckpt = torch.load("checkpoints/ocr/crnn_best.pth", map_location="cpu", weights_only=True)
model.load_state_dict(ckpt["model"])
model.eval()


def to_tensor(img_path=None, white=False):
    if white:
        gray = np.full((40, 120), 255, dtype=np.uint8)
    else:
        img = imread_unicode(img_path)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    r = resize_pad(gray, (32, 128))
    return torch.from_numpy(r.astype(np.float32) / 255.0).sub_(0.5).div_(0.5).unsqueeze(0).unsqueeze(0)


labels = read_ocr_labels("dataset/ocr_dataset/labels/val.txt")
t1 = to_tensor(labels[0][0])
t2 = to_tensor(labels[1][0])
twhite = to_tensor(white=True)

with torch.no_grad():
    f1 = model.cnn(t1).squeeze(1)  # (T, 512)
    f2 = model.cnn(t2).squeeze(1)
    fw = model.cnn(twhite).squeeze(1)

print("CNN feature stats (sample1): mean=%.4f std=%.4f min=%.3f max=%.3f" % (
    f1.mean(), f1.std(), f1.min(), f1.max()))
print("CNN feature stats (white)  : mean=%.4f std=%.4f" % (fw.mean(), fw.std()))

cos12 = torch.nn.functional.cosine_similarity(f1.flatten(), f2.flatten(), dim=0)
cos1w = torch.nn.functional.cosine_similarity(f1.flatten(), fw.flatten(), dim=0)
print(f"Cosine similarity img1 vs img2  : {cos12:.4f}")
print(f"Cosine similarity img1 vs white: {cos1w:.4f}")

# So sánh output cuối
with torch.no_grad():
    for name, t in [("img1", t1), ("img2", t2), ("white", twhite)]:
        logits = model(t)
        texts, _ = model.greedy_decode(logits)
        print(f"{name}: '{texts[0]}'")
