"""Debug shapes qua từng lớp của vietocr để tìm lớp bị lệch chiều."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from src.utils.common import load_yaml

cfg = load_yaml("configs/ocr/vietocr.yaml")

from vietocr.model.transformerocr import VietOCR
from vietocr.model.vocab import Vocab

vocab = Vocab(cfg["vocab"])
model = VietOCR(
    vocab_size=len(vocab),
    backbone=cfg["backbone"],
    cnn_args=dict(cfg["cnn"]),
    transformer_args=dict(cfg["transformer"]),
    seq_modeling=cfg["seq_modeling"],
)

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

print("=== 1. CNN ===")
src = model.cnn(img)
print("cnn output:", tuple(src.shape))  # expect (W, N, 256)

print("=== 2. Transformer full forward ===")
try:
    out = model(img, tgt.T, tgt_key_padding_mask=mask)
    print("forward OK:", tuple(out.shape))
except RuntimeError as e:
    print("FAIL:", e)
    print("=== Debug từng phần ===")
    tr = model.transformer
    print("d_model:", tr.d_model, "nhead:", tr.transformer.encoder.layers[0].self_attn.num_heads)
    # pos enc encoder
    import math
    s2 = tr.pos_enc(src * math.sqrt(tr.d_model))
    print("src sau pos_enc:", tuple(s2.shape))
    mem = tr.transformer.encoder(s2)
    print("memory:", tuple(mem.shape))
    t2 = tr.pos_enc(tr.embed_tgt(tgt.T) * math.sqrt(tr.d_model))
    print("tgt sau embed+pos:", tuple(t2.shape))
    try:
        dec = tr.transformer.decoder(t2, mem, tgt_mask=tr.gen_nopeek_mask(tgt.T.shape[0]))
        print("decoder OK:", tuple(dec.shape))
    except RuntimeError as e2:
        print("decoder FAIL:", e2)
        # test encoder self-attn riêng
        print("--- encoder layer test ---")
        layer = tr.transformer.encoder.layers[0]
        q = k = s2
        try:
            a = layer.self_attn(q, k, s2)
            print("self_attn OK:", tuple(a.shape))
        except RuntimeError as e3:
            print("self_attn FAIL:", e3)
