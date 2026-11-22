"""Test overfit: model có học nổi 32 mẫu không? (chẩn đoán bug kiến trúc/training)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

from src.data.ocr_labels import read_ocr_labels
from src.ocr.crnn.dataset import OCRDataset, collate_fn
from src.ocr.crnn.model import CRNN
from src.utils.common import load_yaml

torch.manual_seed(0)
cfg = load_yaml("configs/ocr/crnn.yaml")
charset = cfg["charset"]

ds = OCRDataset("dataset/ocr_dataset/labels/train.txt", charset, (32, 128))
n = 32
subset = Subset(ds, list(range(n)))
loader = DataLoader(subset, batch_size=16, shuffle=False, collate_fn=collate_fn, num_workers=0)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = CRNN(charset=charset, hidden=cfg["model"]["hidden"], num_lstm_layers=cfg["model"]["num_lstm_layers"]).to(device)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
ctc = nn.CTCLoss(blank=0, zero_infinity=True)
T = 32

targets_text = [t for _, t in ds.labels[:n]]
print("Targets:", targets_text)

model.train()
for step in range(400):
    for images, targets, lengths in loader:
        images, targets, lengths = images.to(device), targets.to(device), lengths.to(device)
        opt.zero_grad()
        logits = model(images)
        loss = ctc(logits.log_softmax(-1), targets[:, : lengths.max()],
                   torch.full((images.shape[0],), T, dtype=torch.long, device=device), lengths)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()

    if step % 50 == 0 or step == 399:
        model.eval()
        with torch.no_grad():
            logits = model(images.to(device))
            preds, _ = model.greedy_decode(logits)
        model.train()
        print(f"step {step:3d} | loss={loss.item():.4f} | pred0='{preds[0]}' target0='{targets_text[0]}'")

# Kiểm tra sau khi overfit: decode toàn bộ 32 mẫu
model.eval()
correct = 0
with torch.no_grad():
    for images, targets, lengths in loader:
        logits = model(images.to(device))
        preds, _ = model.greedy_decode(logits)
        for p, tt in zip(preds, [targets_text[i] for i in range(len(preds))]):
            if p == tt:
                correct += 1
print(f"\nĐúng hoàn toàn sau overfit: {correct}/{n}")
