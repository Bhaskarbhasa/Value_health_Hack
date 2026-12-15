"""Pairwise metrics (the competition metric) computed from contingency counts, so a
40k-record evaluation never materialises 800M pairs."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _c2(x):
    x = np.asarray(x, dtype=np.int64)
    return x * (x - 1) // 2


def pairwise_prf(pred: pd.Series, truth: pd.Series) -> dict:
    """pred / truth: aligned label Series (same index). Returns precision, recall, F1 over
    pairs of records placed in the same entity."""
    df = pd.DataFrame({"p": pred.values, "t": truth.values})
    tp = _c2(df.groupby(["p", "t"]).size().values).sum()
    pp = _c2(df.groupby("p").size().values).sum()
    tt = _c2(df.groupby("t").size().values).sum()
    prec = tp / pp if pp else 1.0
    rec = tp / tt if tt else 1.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"precision": float(prec), "recall": float(rec), "f1": float(f1),
            "pred_pairs": int(pp), "true_pairs": int(tt), "tp_pairs": int(tp)}


def pair_codes(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    lo, hi = np.minimum(a, b).astype(np.int64), np.maximum(a, b).astype(np.int64)
    return (lo << 32) | hi


def true_pair_codes(entity: np.ndarray) -> np.ndarray:
    """All true-match pairs as codes over row positions (fine for dev/train sizes)."""
    order = np.argsort(entity, kind="stable")
    e = entity[order]
    change = np.flatnonzero(np.r_[True, e[1:] != e[:-1]])
    sizes = np.diff(np.r_[change, len(e)])
    out = []
    for s in np.unique(sizes):
        if s < 2:
            continue
        st = change[sizes == s]
        m = order[st[:, None] + np.arange(s)[None, :]]
        iu, ju = np.triu_indices(s, 1)
        out.append(pair_codes(m[:, iu].ravel(), m[:, ju].ravel()))
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)
