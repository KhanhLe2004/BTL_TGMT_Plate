"""CTC prefix beam search (không cần thư viện ngoài).

Dùng cho CRNN inference: beam search thường tốt hơn greedy 1–3 điểm exact.
Logits: (T, C) hoặc (T, 1, C) — blank = 0, charset index 1..C-1.
"""
from __future__ import annotations

import numpy as np
import torch

NEG_INF = -1e30


def _logsumexp(a: float, b: float) -> float:
    if a <= NEG_INF and b <= NEG_INF:
        return NEG_INF
    m = max(a, b)
    return m + np.log(np.exp(a - m) + np.exp(b - m))


def ctc_beam_search(
    logits: torch.Tensor,
    charset: str,
    beam_size: int = 10,
    topk: int = 10,
) -> list[tuple[str, float]]:
    """Trả danh sách (text, log_prob) sorted giảm dần."""
    if logits.ndim == 3:
        logits = logits[:, 0, :]
    logp = torch.log_softmax(logits.float(), dim=-1).cpu().numpy()
    T, C = logp.shape
    k = min(topk, C)

    # prefix -> (log p_blank, log p_nonblank)
    beam: dict[tuple[int, ...], tuple[float, float]] = {(): (0.0, NEG_INF)}

    for t in range(T):
        row = logp[t]
        idx = np.argpartition(-row, k - 1)[:k]
        idx = idx[np.argsort(-row[idx])]
        nxt: dict[tuple[int, ...], tuple[float, float]] = {}

        def add(prefix: tuple[int, ...], pb: float, pnb: float) -> None:
            old_b, old_nb = nxt.get(prefix, (NEG_INF, NEG_INF))
            nxt[prefix] = (_logsumexp(old_b, pb), _logsumexp(old_nb, pnb))

        for prefix, (pb, pnb) in beam.items():
            p_total = _logsumexp(pb, pnb)
            last = prefix[-1] if prefix else -1
            for c in idx:
                lp = float(row[c])
                if c == 0:
                    add(prefix, p_total + lp, NEG_INF)
                elif c == last:
                    # lặp ký tự cuối: giữ prefix (collapse) hoặc thêm mới
                    add(prefix, NEG_INF, pnb + lp)
                    add(prefix + (int(c),), NEG_INF, pb + lp)
                else:
                    add(prefix + (int(c),), NEG_INF, p_total + lp)

        # prune
        items = sorted(
            nxt.items(),
            key=lambda kv: _logsumexp(kv[1][0], kv[1][1]),
            reverse=True,
        )[:beam_size]
        beam = dict(items)

    out = []
    for prefix, (pb, pnb) in beam.items():
        score = _logsumexp(pb, pnb)
        text = "".join(charset[i - 1] for i in prefix if 0 < i <= len(charset))
        out.append((text, float(score)))
    out.sort(key=lambda x: x[1], reverse=True)
    return out
