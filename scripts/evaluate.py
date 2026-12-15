"""Evaluate the trained pipeline on a split and write predictions + error analysis.

  python scripts/evaluate.py --split dev
  python scripts/evaluate.py --split test --confirm-final     # sealed set: run once, last

The test split is refused without --confirm-final so it cannot be touched by accident
while tuning. No threshold is chosen here: thresholds come from the model artifact
(selected on DEV in scripts/train.py)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from pm.data import load_norm, load_truth, load_raw
from pm.metrics import pairwise_prf, pair_codes, true_pair_codes
from pm.model import Matcher
from pm.pipeline import resolve
from pm.cluster import constrained_clusters, connected_components
from pm.review import build_review_queue
from pm.features import pair_features
from pm.rules import rule_prob

def pairs_in_clusters(labels):
    return true_pair_codes(np.asarray(labels))

def describe(codes, n, truth, raw, label):
    """Group error pairs by source pair, lookalike flags, household relation."""
    a, b = (codes >> 32).astype(int), (codes & 0xFFFFFFFF).astype(int)
    src = raw["source"].astype(int).to_numpy()
    sp = [f"S{min(x,y)}-S{max(x,y)}" for x, y in zip(src[a], src[b])]
    fl = truth["flags"].fillna("").to_numpy()
    flags = []
    for x, y in zip(fl[a], fl[b]):
        s = set(filter(None, (x + "|" + y).split("|")))
        flags.append(",".join(sorted(s & {"twin", "jr_sr", "namesake", "drift", "messy", "married_name", "moved_out"})) or "none")
    same_hh = (truth["household_id"].to_numpy()[a] == truth["household_id"].to_numpy()[b])
    return pd.DataFrame({"a": a, "b": b, "source_pair": sp, "flags": flags, "same_household": same_hh})

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test", "train"])
    ap.add_argument("--confirm-final", action="store_true")
    ap.add_argument("--model", default=str(ROOT / "models" / "matcher.joblib"))
    a = ap.parse_args()
    if a.split == "test" and not a.confirm_final:
        sys.exit("refusing to evaluate the sealed test split without --confirm-final")
    m = Matcher.load(a.model)
    n = load_norm(a.split); raw = load_raw(a.split); tr = load_truth(a.split)
    tr = tr.set_index("record_id").loc[n.record_id].reset_index()
    truth_ent = tr["entity_id"]
    t0 = time.time(); labels, (ia, ib, F, p), conflicts, tm = resolve(n, m); total_s = time.time() - t0
    rep = {"split": a.split, "model_version": m.version, "thresholds": m.thresholds, "records": len(n), "timings_s": {**tm, "total": total_s}}
    ent_s = pd.Series(truth_ent.values)
    rep["final"] = pairwise_prf(pd.Series(labels), ent_s)
    # baselines for improvement-over-baseline
    key = n["first"] + "|" + n["last"] + "|" + n["dob"]
    key = key.where(n["dob"] != "", pd.Series(np.arange(len(n)).astype(str), index=n.index))
    rep["baseline_exact_name_dob"] = pairwise_prf(pd.Series(pd.factorize(key)[0]), ent_s)
    rp = rule_prob(F)
    rep["baseline_rules_cc"] = pairwise_prf(pd.Series(connected_components(len(n), ia, ib, rp, 0.5)), ent_s)
    rep["gbm_connected_components"] = pairwise_prf(pd.Series(connected_components(len(n), ia, ib, p, m.thresholds["link"])), ent_s)
    # blocking quality
    tc = true_pair_codes(pd.factorize(truth_ent)[0]); cc = pair_codes(ia, ib)
    rep["blocking"] = {"candidate_pairs": int(len(ia)), "all_pairs": int(len(n) * (len(n) - 1) // 2),
                       "reduction_ratio": float(1 - len(ia) / (len(n) * (len(n) - 1) / 2)),
                       "pair_completeness": float(np.isin(tc, cc).mean())}
    # review queue
    q = build_review_queue(n, ia, ib, F, p, labels, conflicts, m)
    rep["review_queue"] = {"items": int(len(q)), "per_1000_records": float(1000 * len(q) / len(n)),
                           "by_kind": q["kind"].value_counts().to_dict()}
    rid = n["record_id"].to_numpy(); pos = {r: i for i, r in enumerate(rid)}
    qc = pair_codes(np.array([pos[x] for x in q.record_id_a]), np.array([pos[x] for x in q.record_id_b])) if len(q) else np.empty(0, dtype=np.int64)
    pred_pairs = pairs_in_clusters(labels)
    fp = np.setdiff1d(pred_pairs, tc); fn = np.setdiff1d(tc, pred_pairs)
    rep["errors"] = {"false_merge_pairs": int(len(fp)), "missed_link_pairs": int(len(fn)),
                     "fn_not_candidate": int((~np.isin(fn, cc)).sum()),
                     "fp_in_review_queue": int(np.isin(fp, qc).sum()), "fn_in_review_queue": int(np.isin(fn, qc).sum())}
    # oracle reviewer: queue pairs resolved with ground truth, then re-cluster (upper bound of the human loop)
    if len(q):
        qa = np.array([pos[x] for x in q.record_id_a]); qb = np.array([pos[x] for x in q.record_id_b])
        is_true = np.isin(pair_codes(qa, qb), tc)
        idx = {c: i for i, c in enumerate(cc)}
        p2 = p.copy()
        for x, y, t in zip(qa, qb, is_true):
            j = idx.get(int(pair_codes(np.array([x]), np.array([y]))[0]))
            if j is not None:
                p2[j] = 0.999 if t else 0.0
        lab2 = constrained_clusters(len(n), ia, ib, p2, m.thresholds["link"], max(m.thresholds["veto"], 0.01), m.thresholds["avg"])
        rep["after_oracle_review"] = pairwise_prf(pd.Series(lab2), ent_s)
    # error breakdowns
    for name, codes in (("false_merges", fp), ("missed_links", fn)):
        d = describe(codes, n, tr, raw, name)
        rep[f"{name}_by_source_pair"] = d["source_pair"].value_counts().head(12).to_dict()
        rep[f"{name}_by_cohort"] = d["flags"].value_counts().head(12).to_dict()
        if name == "false_merges":
            rep["false_merges_same_household"] = int(d["same_household"].sum())
        d.to_csv(ROOT / "reports" / f"errors_{name}_{a.split}.csv.gz", index=False)
    # missed-link field analysis: which fields disagree on the missed true pairs (scored low)
    if len(fn):
        sub = fn[:20000]
        fa, fb = (sub >> 32).astype(int), (sub & 0xFFFFFFFF).astype(int)
        FF = pair_features(n, fa, fb, m.stats)
        rep["missed_link_field_profile"] = {
            "dob_mismatch": float((FF["dob_eq"] == 0).mean()), "surname_mismatch": float((FF["l_exact"] == 0).mean()),
            "first_name_mismatch(non-nick)": float(((FF["f_exact"] == 0) & (FF["f_nick"] != 1)).mean()),
            "phone_missing_or_diff": float((FF["phone_eq"] != 1).mean()), "address_missing_or_diff": float((FF["house_eq"] != 1).mean()),
            "insurance_missing_or_diff": float((FF["ins_eq"] != 1).mean()), "sample": int(len(sub))}
    # recall by source pair on all true pairs
    d = describe(tc, n, tr, raw, "all")
    d["found"] = np.isin(tc, pred_pairs)
    rep["recall_by_source_pair"] = d.groupby("source_pair")["found"].mean().round(4).to_dict()
    rep["recall_by_cohort"] = d.groupby("flags")["found"].mean().round(4).to_dict()
    rep["pair_counts_by_cohort"] = d["flags"].value_counts().to_dict()
    # batch breakdown for the kickoff requirement (fifth source)
    src5 = raw["source"].astype(int).to_numpy() == 5
    if src5.any():
        inv5 = src5[(tc >> 32).astype(int)] | src5[(tc & 0xFFFFFFFF).astype(int)]
        rep["recall_pairs_involving_source5"] = float(np.isin(tc[inv5], pred_pairs).mean())
        pinv5 = src5[(pred_pairs >> 32).astype(int)] | src5[(pred_pairs & 0xFFFFFFFF).astype(int)]
        rep["precision_pairs_involving_source5"] = float(np.isin(pred_pairs[pinv5], tc).mean())
    # outputs
    out = pd.DataFrame({"record_id": n["record_id"], "entity_id": [f"P{x:07d}" for x in pd.Series(labels).map(pd.Series(rid, index=labels).groupby(level=0).min()).to_numpy()]})
    (ROOT / "predictions").mkdir(exist_ok=True); (ROOT / "reports").mkdir(exist_ok=True)
    out.to_csv(ROOT / "predictions" / f"{a.split}_predictions.csv", index=False)
    q.to_csv(ROOT / "reports" / f"review_queue_{a.split}.csv.gz", index=False)
    (ROOT / "reports" / f"eval_{a.split}.json").write_text(json.dumps(rep, indent=2, default=float))
    print(json.dumps({k: rep[k] for k in ("final", "baseline_exact_name_dob", "baseline_rules_cc", "gbm_connected_components", "blocking", "review_queue", "errors", "after_oracle_review") if k in rep}, indent=2, default=float))

if __name__ == "__main__":
    main()
