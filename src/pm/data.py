"""Loading helpers: raw split CSV -> normalised frame (cached) and truth labels."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .normalize import normalize_frame

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
WORK = DATA / "work"


def load_raw(split: str) -> pd.DataFrame:
    return pd.read_csv(DATA / "records" / f"{split}.csv", dtype=str, keep_default_na=False)


def load_truth(split: str) -> pd.DataFrame:
    """Evaluation-only labels. Never import this from training/serving code paths."""
    t = pd.read_csv(DATA / "truth" / f"truth_{split}.csv", dtype=str, keep_default_na=False)
    t["record_id"] = t["record_id"].astype(int)
    return t


def load_norm(split: str, refresh: bool = False) -> pd.DataFrame:
    WORK.mkdir(parents=True, exist_ok=True)
    cache = WORK / f"norm_{split}.parquet"
    if cache.exists() and not refresh:
        return pd.read_parquet(cache)
    n = normalize_frame(load_raw(split))
    n.to_parquet(cache, index=False)
    return n
