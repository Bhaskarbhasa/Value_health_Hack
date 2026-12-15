"""Kickoff requirement: fifth source + a late batch linked WITHOUT re-running everything.

Protocol on one split (default dev):
  A  batch resolve of sources 1-4 only                   (the original system)
  B  + source 5 (full re-run on base+src5)               (new format, extra e-mail field)
  C  B's entities, then the late batch is linked ONE RECORD AT A TIME with Linker/MemoryStore
  D  full re-run on everything (upper bound / cost reference)
Reports pairwise P/R/F1 for each and the wall-clock of C vs D.
Test split needs --confirm-final (same rule as evaluate.py)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from pm.data import load_norm, load_raw, load_truth
from pm.linker import Linker
from pm.metrics import pairwise_prf
from pm.model import Matcher
from pm.pipeline import resolve
from pm.store import MemoryStore

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["dev", "test"])
    ap.add_argument("--confirm-final", action="store_true")
    ap.add_argument("--model", default=str(ROOT / "models" / "matcher.joblib"))
    a = ap.parse_args()
    if a.split == "test" and not a.confirm_final:
        sys.exit("refusing to touch the sealed test split without --confirm-final")
    m = Matcher.load(a.model)
    n = load_norm(a.split); raw = load_raw(a.split); tr = load_truth(a.split).set_index("record_id").loc[n.record_id].reset_index()
    ent = tr["entity_id"]; batch = raw["batch"].to_numpy()
    def f1(idx, labels): return pairwise_prf(pd.Series(labels), pd.Series(ent.to_numpy()[idx]))
    rep = {"split": a.split, "model_version": m.version, "records": {b: int((batch == b).sum()) for b in ("base", "src5", "late")}}
    i_base = np.flatnonzero(batch == "base"); i_b5 = np.flatnonzero(np.isin(batch, ["base", "src5"])); i_all = np.arange(len(n))
    t = time.time(); lab_a, *_ = resolve(n.iloc[i_base].reset_index(drop=True), m); rep["A_sources_1_4"] = {**f1(i_base, lab_a), "seconds": round(time.time() - t, 1)}
    t = time.time(); lab_b, *_ = resolve(n.iloc[i_b5].reset_index(drop=True), m); tb = time.time() - t
    rep["B_plus_source5_full_rerun"] = {**f1(i_b5, lab_b), "seconds": round(tb, 1)}
    # --- C: incremental
    store = MemoryStore(); nd = n.to_dict("records")
    ents = {}
    for k, i in enumerate(i_b5):
        e = ents.setdefault(int(lab_b[k]), store.new_entity())
        store.add_record(int(nd[i]["record_id"]), {}, nd[i], e, 1.0, "auto", m.version)
    lk = Linker(store, m)
    late_idx = np.flatnonzero(batch == "late"); late_idx = late_idx[np.argsort(raw["record_date"].to_numpy()[late_idx], kind="stable")]
    t = time.time(); dec = {"auto": 0, "new_entity": 0}; n_rev = 0
    for i in late_idx:
        res = lk.link(None, nd[i], record_id=int(nd[i]["record_id"]), batch="late", explain=False); dec[res.decision] += 1; n_rev += len(res.reviews)
    tc = time.time() - t
    final = pd.Series({int(r): store.entity_of[int(r)] for r in n.record_id.to_numpy()})
    lab_c = final.loc[n.record_id.to_numpy()].to_numpy()
    rep["C_incremental_late_batch"] = {**f1(i_all, lab_c), "seconds": round(tc, 1), "ms_per_record": round(1000 * tc / max(len(late_idx), 1), 1),
                                       "decisions": dec, "review_items": n_rev}
    t = time.time(); lab_d, *_ = resolve(n, m); td = time.time() - t
    rep["D_full_rerun_everything"] = {**f1(i_all, lab_d), "seconds": round(td, 1)}
    # evaluate on late-batch records only: did each get the right entity? (pair-level on pairs touching a late record)
    late_mask = batch == "late"
    def late_recall(lab):
        s = pd.DataFrame({"e": ent.to_numpy(), "l": lab, "late": late_mask})
        # pair counts restricted to pairs with >=1 late record = all pairs - pairs among non-late
        def pairs(df, key): return int((df.groupby(key).size().pipe(lambda x: x * (x - 1) // 2)).sum())
        def pairs_cross(sub): return int(sub.groupby(["e", "l"]).size().pipe(lambda x: x * (x - 1) // 2).sum())
        nl = s[~s.late]
        true_all, true_nl = pairs(s, "e"), pairs(nl, "e"); pred_all, pred_nl = pairs(s, "l"), pairs(nl, "l")
        tp_all, tp_nl = pairs_cross(s), pairs_cross(nl)
        tpp, tt, pp = tp_all - tp_nl, true_all - true_nl, pred_all - pred_nl
        pr, rc = tpp / max(pp, 1), tpp / max(tt, 1)
        return {"precision": pr, "recall": rc, "f1": 2 * pr * rc / max(pr + rc, 1e-12)}
    rep["late_pairs_only"] = {"incremental": late_recall(lab_c), "full_rerun": late_recall(lab_d)}
    (ROOT / "reports").mkdir(exist_ok=True)
    (ROOT / "reports" / f"incremental_{a.split}.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))

if __name__ == "__main__":
    main()
