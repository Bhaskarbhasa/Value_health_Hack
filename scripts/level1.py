"""LEVEL 1 - block + rule-score. Reports blocking quality and pair P/R on DEV.
Outputs reports/level1_dev_pairs.csv.gz (candidate pairs with match scores)."""
import json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from pm.data import load_norm, load_truth
from pm.blocking import candidate_pairs
from pm.features import pair_features, NameStats
from pm.metrics import pair_codes, true_pair_codes
from pm.rules import rule_prob, RULE_VERSION

def main():
    n = load_norm("dev"); tr = load_truth("dev")
    ent = tr.set_index("record_id").loc[n.record_id, "entity_id"].to_numpy()
    stats = NameStats.fit(load_norm("train"))
    t = time.time(); a, b, bp = candidate_pairs(n, return_by_pass=True); tb = time.time() - t
    tc = true_pair_codes(ent); cc = pair_codes(a, b)
    comp = float(np.isin(tc, cc).mean()); rr = 1 - len(a) / (len(n) * (len(n) - 1) / 2)
    F = pair_features(n, a, b, stats); p = rule_prob(F)
    y = np.isin(cc, tc)
    out = {"rule_version": RULE_VERSION, "records": len(n), "candidate_pairs": int(len(a)),
           "all_pairs": int(len(n) * (len(n) - 1) // 2), "reduction_ratio": rr, "pair_completeness": comp,
           "blocking_seconds": round(tb, 2), "per_pass_recall": {k: float(np.isin(tc, v).mean()) for k, v in bp.items()}}
    for thr in (0.3, 0.5, 0.7, 0.9):
        pred = p >= thr; tp = int((pred & y).sum())
        # recall is over ALL true pairs (pairs blocking missed count as misses)
        prec = tp / max(pred.sum(), 1); rec = tp / len(tc)
        out[f"thr_{thr}"] = {"precision": prec, "recall": rec, "f1": 2 * prec * rec / (prec + rec + 1e-12)}
    print(json.dumps(out, indent=2))
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "level1_dev.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame({"record_id_a": n.record_id.to_numpy()[a], "record_id_b": n.record_id.to_numpy()[b],
                  "score": p.round(4), "is_true_match": y}).to_csv(ROOT / "reports" / "level1_dev_pairs.csv.gz", index=False)

if __name__ == "__main__":
    main()
