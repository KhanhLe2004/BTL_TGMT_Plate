"""Kiểm tra nhanh vietocr: build model, forward, decode — chạy CPU."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from src.utils.common import load_yaml

cfg = load_yaml("configs/ocr/vietocr.yaml")

from vietocr.model.transformerocr import VietOCR
from vietocr.model.vocab import Vocab

vocab = Vocab(cfg["vocab"])
print("Vocab size:", len(vocab), "| chars:", cfg["vocab"])

model = VietOCR(
    vocab_size=len(vocab),
    backbone=cfg["backbone"],
    cnn_args=dict(cfg["cnn"]),
    transformer_args=dict(cfg["transformer"]),
    seq_modeling=cfg["seq_modeling"],
)
print("Model params: %.2fM" % (sum(p.numel() for p in model.parameters()) / 1e6))

# Forward train mode (teacher forcing)
img = torch.rand(2, 3, 32, 128)
word1 = torch.tensor(vocab.encode("29N192511"), dtype=torch.long)
word2 = torch.tensor(vocab.encode("59X112345"), dtype=torch.long)
max_len = max(len(word1), len(word2))
tgt = torch.zeros(2, max_len, dtype=torch.long)
tgt[0, : len(word1)] = word1
tgt[1, : len(word2)] = word2
mask = torch.zeros(2, max_len, dtype=torch.bool)
mask[0, len(word1) - 1 :] = True
mask[1, len(word2) - 1 :] = True

out = model(img, tgt.T, tgt_key_padding_mask=mask)
print("Forward output:", tuple(out.shape), "(B, T, V) ✓")

# Greedy decode giống trong src/ocr/vietocr/model.py (batch=1 xuyên suốt)
import torch.nn.functional as F

model.eval()
img1 = torch.rand(1, 3, 32, 128)
with torch.no_grad():
    src = model.cnn(img1)
    memory = model.transformer.forward_encoder(src)
    sent = [1]
    for _ in range(12):
        t = torch.LongTensor([[s] for s in sent])
        o, memory = model.transformer.forward_decoder(t, memory)
        prob = F.softmax(o[:, -1, :], dim=-1)
        val, idx = prob.max(dim=-1)
        val, idx = float(val[0]), int(idx[0])
        if idx == 2:
            break
        sent.append(idx)
print("Decoded (ngẫu nhiên, chưa train):", repr(vocab.decode(sent)))

# Kiểm tra src/ocr/vietocr/model.py import được
from src.ocr.vietocr.model import build_model, VietOCRModel

m2, v2 = build_model(cfg, "cpu")
print("build_model OK:", type(m2).__name__, "| vocab:", len(v2))
print("TẤT CẢ KHỚP ✓")
