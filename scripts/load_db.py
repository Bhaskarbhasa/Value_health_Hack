"""Load the generated records into PostgreSQL and the batch-resolved entities.

One command (see README):  python scripts/load_db.py --reset

Order mirrors the kickoff change:
  1. 001_schema.sql         (four-source schema)
  2. COPY the 'base' batch  (sources 1-4)
  3. 002_fifth_source_email.sql  applied to the POPULATED table (5th source + e-mail)
  4. COPY the src5 + late batches
  5. 003_indexes.sql        (indexes after bulk load = faster build)
  6. batch-resolve each split with the trained model -> entity + record_entity (+ review_queue)
  7. optionally link the dev 'late' batch ONLINE through Linker(PgStore) (--late-incremental)
"""
import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, psycopg
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "src"))
from dotenv import load_dotenv
load_dotenv(ROOT / ".env")
from pm.data import load_norm, load_raw
from pm.model import Matcher
from pm.pipeline import resolve
from pm.review import build_review_queue
from pm.store import COLMAP, PgStore
from pm.linker import Linker

MIG = ROOT / "db" / "migrations"
PG_COLS = ["record_id", "source", "source_key", "batch", "record_date", "raw"] + [c for k, c in COLMAP.items() if c not in ("source", "record_date")]
NORM_KEYS = [k for k, c in COLMAP.items() if c not in ("source", "record_date")]

def copy_records(conn, raw, norm, with_email):
    cols = [c for c in PG_COLS if with_email or c != "email_norm"]
    keys = [k for k in NORM_KEYS if with_email or COLMAP[k] != "email_norm"]
    raw_cols = ["source", "full_name", "first_name", "last_name", "dob_raw", "sex_raw", "phone_raw", "address_raw", "city", "state", "zip", "insurance_raw", "email", "record_date", "batch"]
    with conn.cursor().copy(f"COPY source_record ({', '.join(cols)}) FROM STDIN") as cp:
        rr = raw.to_dict("records"); nn = norm.to_dict("records")
        for r, n in zip(rr, nn):
            row = [int(r["record_id"]), int(r["source"]), str(r["record_id"]), r["batch"], r["record_date"],
                   json.dumps({k: r[k] for k in raw_cols})]
            for k in keys:
                v = n[k]
                row.append(None if (k == "dob" and not v) else (int(v) if k == "dob_year" else v))
            cp.write_row(row)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dsn", default=os.environ.get("DATABASE_URL", "postgresql://pm:pm@localhost:5432/pm"))
    ap.add_argument("--reset", action="store_true")
    ap.add_argument("--late-incremental", action="store_true", help="link the dev late batch online via PgStore")
    a = ap.parse_args()
    m = Matcher.load(os.environ.get("PM_MODEL_PATH", str(ROOT / "models" / "matcher.joblib")))
    conn = psycopg.connect(a.dsn, autocommit=True)
    if a.reset:
        conn.execute("DROP TABLE IF EXISTS review_queue, record_entity_history, record_entity, entity, source_record CASCADE")
        conn.execute("DROP FUNCTION IF EXISTS merge_entities(bigint,bigint,text), unmerge_record(bigint), forbid_mutation(), log_record_entity() CASCADE")
    t = time.time()
    conn.execute((MIG / "001_schema.sql").read_text())
    raws = {s: load_raw(s) for s in ("train", "dev", "test")}
    norms = {s: load_norm(s) for s in ("train", "dev", "test")}
    held = set()
    if a.late_incremental:
        held = set(raws["dev"].loc[raws["dev"]["batch"] == "late", "record_id"].astype(int))
    raw_all = pd.concat(raws.values(), ignore_index=True); norm_all = pd.concat(norms.values(), ignore_index=True)
    mask_base = (raw_all["batch"] == "base").to_numpy()
    mask_hold = raw_all["record_id"].astype(int).isin(held).to_numpy()
    print("phase 1: base batch (sources 1-4)", int(mask_base.sum()))
    copy_records(conn, raw_all[mask_base], norm_all[mask_base], with_email=False)
    print("phase 2: migration 002 on populated table")
    conn.execute((MIG / "002_fifth_source_email.sql").read_text())
    rest = ~mask_base & ~mask_hold
    copy_records(conn, raw_all[rest], norm_all[rest], with_email=True)
    print("loaded source_record rows:", conn.execute("SELECT count(*) FROM source_record").fetchone()[0], f"({time.time()-t:.0f}s)")
    t = time.time(); conn.execute((MIG / "003_indexes.sql").read_text()); conn.execute("ANALYZE source_record")
    print(f"indexes built ({time.time()-t:.0f}s)")
    # ---- batch resolution per split (records of that split that are loaded)
    next_ent = 1; rows_re = []; rows_q = []
    for s in ("train", "dev", "test"):
        n = norms[s]; keep = ~n["record_id"].isin(held)
        n = n[keep].reset_index(drop=True)
        labels, (ia, ib, F, p), conflicts, tm = resolve(n, m)
        q = build_review_queue(n, ia, ib, F, p, labels, conflicts, m)
        lab_ids = pd.factorize(labels)[0]
        ent_ids = lab_ids + next_ent; next_ent += int(lab_ids.max()) + 1
        # score of a record = its best intra-cluster pair prob (1.0 for singletons: no competing evidence)
        best = np.zeros(len(n)); same = labels[ia] == labels[ib]
        np.maximum.at(best, ia[same], p[same]); np.maximum.at(best, ib[same], p[same])
        best[best == 0] = 1.0
        rows_re.append(pd.DataFrame({"record_id": n["record_id"].astype(int), "entity_id": ent_ids, "match_score": best.clip(0, 1)}))
        q["split"] = s; rows_q.append(q)
        print(f"[{s}] records={len(n)} entities={lab_ids.max()+1} review_items={len(q)}")
    re_df = pd.concat(rows_re, ignore_index=True)
    with conn.cursor().copy("COPY entity (entity_id) FROM STDIN") as cp:
        for e in sorted(set(re_df.entity_id)):
            cp.write_row((int(e),))
    conn.execute("SELECT setval(pg_get_serial_sequence('entity','entity_id'), %s)", (int(re_df.entity_id.max()),))
    with conn.cursor().copy("COPY record_entity (record_id, entity_id, match_score, decision, model_version) FROM STDIN") as cp:
        for r in re_df.itertuples(index=False):
            cp.write_row((int(r.record_id), int(r.entity_id), float(r.match_score), "auto", m.version))
    qd = pd.concat(rows_q, ignore_index=True)
    with conn.cursor().copy("COPY review_queue (record_id_a, record_id_b, score, reasons, kind, model_version) FROM STDIN") as cp:
        for r in qd.itertuples(index=False):
            cp.write_row((int(r.record_id_a), int(r.record_id_b), float(r.score), r.reasons, r.kind, m.version))
    conn.execute("ANALYZE")
    print("entities:", conn.execute("SELECT count(*) FROM entity").fetchone()[0], "links:", conn.execute("SELECT count(*) FROM record_entity").fetchone()[0],
          "review pending:", conn.execute("SELECT count(*) FROM review_queue WHERE status='pending'").fetchone()[0])
    conn.close()
    if a.late_incremental and held:
        store = PgStore(a.dsn); lk = Linker(store, m)
        late = raws["dev"][raws["dev"]["record_id"].astype(int).isin(held)].copy()
        late = late.sort_values("record_date"); nn = norms["dev"].set_index("record_id")
        t = time.time(); dec = {"auto": 0, "new_entity": 0}
        for r in late.to_dict("records"):
            rid = int(r["record_id"]); res = lk.link(r, nn.loc[rid].to_dict() | {"record_id": rid}, record_id=rid, batch="late")
            dec[res.decision] += 1
        print(f"online-linked {len(late)} late records via PostgreSQL in {time.time()-t:.0f}s: {dec}")
        store.close()

if __name__ == "__main__":
    main()
