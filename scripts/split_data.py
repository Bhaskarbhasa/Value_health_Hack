"""Seal the test set BEFORE any modelling.

Households (not records, not entities) are assigned to a split with a seeded RNG, so
  * no entity and no family/twin cluster straddles two splits  -> no leakage and
    lookalikes always live in the same split they must be separated in;
  * the split depends only on (seed, household id), not on any feature or model.

Outputs
  data/records/{train,dev,test}.csv   source records (no truth)
  data/truth/truth_{train,dev,test}.csv
  data/split_manifest.json            seed, sizes, sha256 of every file (commit this)

Run:  python scripts/split_data.py [--seed 20260101]
Modelling code only ever reads train/dev. `scripts/evaluate_test.py` is the only
reader of the test truth and is run once, last.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TARGET = {"test": 40_000, "dev": 20_000}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    h.update(p.read_bytes())
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=20260101)
    a = ap.parse_args()
    rec = pd.read_csv(DATA / "records" / "all_records.csv", dtype=str, keep_default_na=False)
    tr = pd.read_csv(DATA / "truth" / "truth_all.csv", dtype=str, keep_default_na=False)
    rec["record_id"] = rec["record_id"].astype(int)
    tr["record_id"] = tr["record_id"].astype(int)
    hh_sizes = tr.groupby("household_id").size()
    hh = sorted(hh_sizes.index)
    random.Random(a.seed).shuffle(hh)
    assign, counts = {}, {"test": 0, "dev": 0, "train": 0}
    for h in hh:                                   # fill test first, then dev, rest = train
        n = int(hh_sizes[h])
        if counts["test"] < TARGET["test"]:
            s = "test"
        elif counts["dev"] < TARGET["dev"]:
            s = "dev"
        else:
            s = "train"
        assign[h] = s
        counts[s] += n
    tr["split"] = tr["household_id"].map(assign)
    sp = dict(zip(tr["record_id"], tr["split"]))
    rec["split"] = rec["record_id"].map(sp)
    manifest = {"seed": a.seed, "target": TARGET, "counts": counts, "files": {}}
    for s in ("train", "dev", "test"):
        r = rec[rec.split == s].drop(columns="split").sort_values("record_id")
        t = tr[tr.split == s].drop(columns="split").sort_values("record_id")
        rp, tp = DATA / "records" / f"{s}.csv", DATA / "truth" / f"truth_{s}.csv"
        r.to_csv(rp, index=False)
        t.to_csv(tp, index=False)
        manifest["files"][rp.name] = sha(rp)
        manifest["files"][tp.name] = sha(tp)
        manifest[f"{s}_entities"] = int(t.entity_id.nunique())
    # sanity: no entity crosses splits
    assert tr.groupby("entity_id")["split"].nunique().max() == 1, "entity straddles splits"
    (DATA / "split_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: v for k, v in manifest.items() if k != "files"}, indent=2))


if __name__ == "__main__":
    main()
