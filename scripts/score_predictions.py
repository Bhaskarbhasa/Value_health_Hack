"""Re-score a committed predictions file against the (regenerated) ground truth.

    python scripts/generate_data.py && python scripts/split_data.py     # recreates data/ deterministically
    python scripts/score_predictions.py --split test

Verifies that the regenerated split matches data/split_manifest.json (SHA-256), then prints pairwise
precision / recall / F1. This is the metric computation judges can re-run without retraining."""
import argparse, hashlib, json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from pm.metrics import pairwise_prf

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test"])
    ap.add_argument("--pred", default=None)
    a = ap.parse_args()
    pred = pd.read_csv(ROOT / (a.pred or f"predictions/{a.split}_predictions.csv"), dtype=str)
    tpath = ROOT / "data" / "truth" / f"truth_{a.split}.csv"
    truth = pd.read_csv(tpath, dtype=str)
    man = json.loads((ROOT / "data" / "split_manifest.json").read_text())
    for f in (tpath, ROOT / "data" / "records" / f"{a.split}.csv"):
        ok = hashlib.sha256(f.read_bytes()).hexdigest() == man["files"][f.name]
        print(f"{f.name}: sha256 {'matches manifest' if ok else 'DIFFERS from manifest (different library versions?)'}")
    if set(pred.record_id) != set(truth.record_id) or pred.record_id.duplicated().any():
        sys.exit("predictions must contain exactly one row per record of the split")
    m = pred.merge(truth, on="record_id")
    r = pairwise_prf(m["entity_id_x"], m["entity_id_y"])
    print(f"split={a.split} records={len(m)}  precision={r['precision']:.4f} recall={r['recall']:.4f} F1={r['f1']:.4f}")

if __name__ == "__main__":
    main()
