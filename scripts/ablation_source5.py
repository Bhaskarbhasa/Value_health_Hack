"""Held-out-source ablation (DEV only): how well does a model that NEVER saw source 5 link source-5 records?
Compares it with the production model (trained with source 5) on pairs involving a source-5 record."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from pm.data import load_norm, load_truth
from pm.blocking import candidate_pairs
from pm.features import pair_features, NameStats
from pm.metrics import pair_codes, true_pair_codes
from pm.model import Matcher, train_matcher
from pm.pipeline import resolve

def labelled(n, split, stats):
    tr = load_truth(split).set_index("record_id").loc[n.record_id]
    ent = tr["entity_id"].to_numpy()
    a, b = candidate_pairs(n); F = pair_features(n, a, b, stats)
    return ent, a, b, F, np.isin(pair_codes(a, b), true_pair_codes(ent))

def src5_metrics(n, ent, labels):
    s5 = (n["src"].to_numpy() == 5)
    tc = true_pair_codes(pd.factorize(ent)[0]); pc = true_pair_codes(np.asarray(labels))
    inv = lambda c: s5[(c >> 32).astype(int)] | s5[(c & 0xFFFFFFFF).astype(int)]
    tc5, pc5 = tc[inv(tc)], pc[inv(pc)]
    tp = int(np.isin(pc5, tc5).sum()); pr = tp / max(len(pc5), 1); rc = tp / max(len(tc5), 1)
    return {"precision": pr, "recall": rc, "f1": 2 * pr * rc / (pr + rc), "true_pairs_with_src5": int(len(tc5))}

def main():
    main_m = Matcher.load(ROOT / "models" / "matcher.joblib")
    ntr = load_norm("train"); ntr = ntr[ntr["src"] != 5].reset_index(drop=True)      # source 5 removed from training
    stats = NameStats.fit(ntr)
    _, _, _, Ftr, ytr = labelled(ntr, "train", stats)
    ndv = load_norm("dev"); ent, a, b, Fdv, ydv = labelled(ndv, "dev", stats)
    m5 = train_matcher(Ftr, ytr, Fdv, ydv, stats); m5.thresholds = dict(main_m.thresholds)
    out = {"model_without_source5": m5.version, "production_model": main_m.version}
    for name, m in (("trained_without_source5", m5), ("trained_with_source5(production)", main_m)):
        labels, *_ = resolve(ndv, m)
        out[name] = src5_metrics(ndv, ent, labels)
    (ROOT / "reports" / "ablation_source5_dev.json").write_text(json.dumps(out, indent=2)); print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
