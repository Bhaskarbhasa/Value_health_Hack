"""LEVEL 2 - train the pairwise classifier on TRAIN, tune thresholds on DEV only.
Never touches test records or test truth."""
import itertools, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from pm.data import load_norm, load_truth
from pm.blocking import candidate_pairs
from pm.features import pair_features, NameStats
from pm.metrics import pair_codes, true_pair_codes, pairwise_prf
from pm.model import train_matcher
from pm.cluster import constrained_clusters, connected_components
from pm.rules import rule_prob

def pairs_and_labels(split, stats):
    n = load_norm(split); tr = load_truth(split)
    ent = tr.set_index("record_id").loc[n.record_id, "entity_id"].to_numpy()
    t = time.time(); a, b = candidate_pairs(n); print(f"[{split}] {len(n)} recs -> {len(a)} candidate pairs ({time.time()-t:.1f}s)")
    t = time.time(); F = pair_features(n, a, b, stats); print(f"[{split}] features {F.shape} ({time.time()-t:.1f}s)")
    y = np.isin(pair_codes(a, b), true_pair_codes(ent))
    return n, ent, a, b, F, y

def main():
    ntr = load_norm("train"); stats = NameStats.fit(ntr)
    _, ent_tr, a_tr, b_tr, Ftr, ytr = pairs_and_labels("train", stats)
    ndv, ent_dv, a_dv, b_dv, Fdv, ydv = pairs_and_labels("dev", stats)
    print(f"train positives {ytr.sum()} / {len(ytr)}; dev positives {ydv.sum()} / {len(ydv)}")
    t = time.time(); m = train_matcher(Ftr, ytr, Fdv, ydv, stats); print(f"trained {m.version} in {time.time()-t:.0f}s, best_iter={m.booster.best_iteration}")
    p = m.predict(Fdv)
    dev_true = true_pair_codes(ent_dv); n_true = len(dev_true)
    # ---- pair-level (Level 1/2 outputs)
    def pair_prf(pr, thr):
        pred = pr >= thr; tp = int((pred & ydv).sum()); pc = tp / max(pred.sum(), 1); rc = tp / n_true
        return {"precision": pc, "recall": rc, "f1": 2 * pc * rc / (pc + rc + 1e-12)}
    rules_p = rule_prob(Fdv)
    rep = {"model_version": m.version, "pair_level": {"rules@0.5": pair_prf(rules_p, 0.5), "gbm@0.5": pair_prf(p, 0.5)}}
    # ---- entity-level on dev: sweep clustering params (DEV only)
    truth_s = pd.Series(ent_dv)
    def eval_labels(lab): return pairwise_prf(pd.Series(lab), truth_s)
    rep["entity_level"] = {"exact_name_dob_baseline": None}
    key = ndv["first"] + "|" + ndv["last"] + "|" + ndv["dob"]
    key = key.where(ndv["dob"] != "", pd.Series(np.arange(len(ndv)).astype(str), index=ndv.index))
    rep["entity_level"]["exact_name_dob_baseline"] = eval_labels(pd.factorize(key)[0])
    rep["entity_level"]["rules_cc@0.5"] = eval_labels(connected_components(len(ndv), a_dv, b_dv, rules_p, 0.5))
    best = None; grid = []
    for link, veto, avg in itertools.product([0.4, 0.5, 0.6, 0.7, 0.8, 0.9], [0.0, 0.02, 0.05, 0.1], [0.0, 0.4, 0.5, 0.6]):
        lab = constrained_clusters(len(ndv), a_dv, b_dv, p, link, veto, avg)
        r = eval_labels(lab); grid.append({"link": link, "veto": veto, "avg": avg, **r})
        if best is None or r["f1"] > best[0]["f1"]: best = (r, link, veto, avg)
    for link in (0.5, 0.7, 0.9):
        rep["entity_level"][f"gbm_cc@{link}"] = eval_labels(connected_components(len(ndv), a_dv, b_dv, p, link))
    # Selection rule (dev only): best F1, but among configs within 0.001 F1 of the best prefer one with a
    # non-zero veto - the veto is a cheap safety net for confident non-matches (twins / family).
    gdf = pd.DataFrame(grid); top = gdf[gdf.f1 >= gdf.f1.max() - 0.001].sort_values(["veto", "f1"], ascending=False).iloc[0]
    link, veto, avg = float(top.link), float(top.veto), float(top.avg)
    r = eval_labels(constrained_clusters(len(ndv), a_dv, b_dv, p, link, veto, avg))
    rep["entity_level"]["gbm_constrained(best)"] = {**r, "link": link, "veto": veto, "avg": avg}
    m.thresholds.update({"link": link, "veto": veto, "avg": avg})
    # review band: [lo, link). lo is chosen so pairs below it are < 3% positives
    for lo in (0.05, 0.1, 0.15, 0.2, 0.3):
        sel = (p >= lo) & (p < link); rep[f"band_{lo}"] = {"pairs": int(sel.sum()), "positive_rate": float(ydv[sel].mean()) if sel.any() else 0}
    m.thresholds["review_lo"] = 0.15
    m.meta["dev_report"] = {k: v for k, v in rep.items()}
    m.save(ROOT / "models" / "matcher.joblib")
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / "train_dev_report.json").write_text(json.dumps(rep, indent=2))
    pd.DataFrame(grid).to_csv(ROOT / "reports" / "dev_cluster_grid.csv", index=False)
    imp = pd.Series(m.booster.feature_importance("gain"), index=m.feature_names).sort_values(ascending=False)
    imp.round(1).to_csv(ROOT / "reports" / "feature_importance.csv", header=["gain"])
    print(json.dumps(rep, indent=2)); print(imp.head(15))

if __name__ == "__main__":
    main()
