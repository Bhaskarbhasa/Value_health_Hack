"""Batch pipeline: normalised frame -> candidate pairs -> features -> probabilities -> entities."""
from __future__ import annotations

import time

import pandas as pd

from .blocking import candidate_pairs
from .cluster import constrained_clusters
from .features import pair_features
from .model import Matcher


def score_pairs(norm: pd.DataFrame, matcher: Matcher):
    """-> (ia, ib, F, p). Positions index into `norm`."""
    t = time.time()
    ia, ib = candidate_pairs(norm)
    t_block = time.time() - t
    t = time.time()
    F = pair_features(norm, ia, ib, matcher.stats)
    t_feat = time.time() - t
    p = matcher.predict(F)
    return ia, ib, F, p, {"block_s": t_block, "feature_s": t_feat, "pairs": int(len(ia))}


def resolve(norm: pd.DataFrame, matcher: Matcher):
    """Full batch resolution. Returns labels (cluster id per row), pair table, conflicts, timings."""
    ia, ib, F, p, tm = score_pairs(norm, matcher)
    th = matcher.thresholds
    labels, conflicts = constrained_clusters(len(norm), ia, ib, p, th["link"], th["veto"], th["avg"], True)
    return labels, (ia, ib, F, p), conflicts, tm
