"""Record stores: MemoryStore (tests, evaluation, no-DB demo) and PgStore (PostgreSQL).
Both expose the same small interface used by `linker.Linker`:

    candidates(norm)  -> list[dict]   existing linked records likely to match `norm`
    add_record(...)   -> None         persist source record + link
    new_entity()      -> int
    add_review(...)   -> None
"""
from __future__ import annotations

import datetime as dt
import json
import threading
from collections import defaultdict

from .blocking import PASSES, _swap_dob, record_keys

# normalised-frame column  ->  source_record column
COLMAP = {"first": "first_norm", "middle": "middle_norm", "last": "last_norm", "suffix": "suffix_norm",
          "dob": "dob", "dob_year": "dob_year", "gender": "gender", "phone": "phone_norm",
          "street": "street_norm", "house_no": "house_no", "street_name": "street_name",
          "city": "city_norm", "state": "state_norm", "zip": "zip_norm", "ins_digits": "ins_digits",
          "email": "email_norm", "first_canon": "first_canon", "first_sdx": "first_sdx",
          "last_sdx": "last_sdx", "first_mph": "first_mph", "last_mph": "last_mph", "last_ns": "last_ns",
          "src": "source", "record_date": "record_date"}


class MemoryStore:
    """Dict-based inverted index over the same blocking keys as the batch pipeline."""

    def __init__(self, cap_scale: float = 1.0):
        self.recs: dict[int, dict] = {}
        self.entity_of: dict[int, int] = {}
        self.members: dict[int, list[int]] = defaultdict(list)
        self.index: dict[tuple, list[int]] = defaultdict(list)
        self.reviews: list[dict] = []
        self.links: dict[int, dict] = {}
        self._next_entity = 1
        self._lock = threading.RLock()
        self.cap_scale = cap_scale

    def new_entity(self) -> int:
        with self._lock:
            e = self._next_entity
            self._next_entity += 1
            return e

    def candidates(self, norm: dict) -> list[dict]:
        seen: dict[int, None] = {}
        for p, ks in record_keys(norm).items():
            cap = int(PASSES[p] * self.cap_scale)
            for k in ks:
                lst = self.index.get((p, k), ())
                for rid in (lst[-cap:] if len(lst) > cap else lst):
                    seen[rid] = None
        out = []
        for rid in seen:
            r = dict(self.recs[rid])
            r["record_id"] = rid
            r["entity_id"] = self.entity_of[rid]
            out.append(r)
        return out

    def add_record(self, record_id: int, raw: dict, norm: dict, entity_id: int, score: float,
                   decision: str, model_version: str, batch: str = "live"):
        with self._lock:
            self.recs[record_id] = norm
            self.entity_of[record_id] = entity_id
            self.members[entity_id].append(record_id)
            self.links[record_id] = {"entity_id": entity_id, "score": score, "decision": decision,
                                     "model_version": model_version}
            for p, ks in record_keys(norm).items():
                for k in ks:
                    self.index[(p, k)].append(record_id)

    def add_review(self, a: int, b: int, score: float, reasons: list[str], kind: str, model_version: str):
        if a == b:
            return
        a, b = min(a, b), max(a, b)
        with self._lock:
            if any(r["a"] == a and r["b"] == b for r in self.reviews):
                return
            self.reviews.append({"a": a, "b": b, "score": score, "reasons": reasons, "kind": kind,
                                 "status": "pending", "model_version": model_version})

    def entity_records(self, entity_id: int) -> list[int]:
        return list(self.members.get(entity_id, []))

    def next_record_id(self) -> int:
        return (max(self.recs) + 1) if self.recs else 1


class PgStore:
    """PostgreSQL-backed store. All SQL is parameterised; every candidate query is served by
    an index from db/migrations/003_indexes.sql (see docs/query_plans.md)."""

    def __init__(self, dsn: str):
        import psycopg
        from psycopg.rows import dict_row
        self._psycopg, self._dict_row = psycopg, dict_row
        self.dsn = dsn
        self.conn = psycopg.connect(dsn, row_factory=dict_row)
        self._lock = threading.RLock()

    def close(self):
        self.conn.close()

    def new_entity(self) -> int:
        with self._lock, self.conn.transaction():
            return self.conn.execute("INSERT INTO entity DEFAULT VALUES RETURNING entity_id").fetchone()["entity_id"]

    # ------------------------------------------------------------ candidate retrieval
    def candidate_sql(self, norm: dict):
        """Return (sql, params). One LIMITed index-backed subquery per blocking pass, UNIONed."""
        parts, params = [], {}
        c = lambda p: int(PASSES[p])  # noqa: E731
        if norm["last_sdx"] and norm["dob_year"]:
            parts.append("(SELECT record_id FROM source_record WHERE last_sdx = %(lsdx)s AND dob_year = %(year)s LIMIT %(c1)s)")
            params.update(lsdx=norm["last_sdx"], year=int(norm["dob_year"]), c1=c("sdxlast_year"))
        if norm["dob"] and norm["first"]:
            parts.append("(SELECT record_id FROM source_record WHERE dob = %(dob)s AND left(first_norm, 1) = %(fi)s LIMIT %(c2)s)")
            params.update(dob=norm["dob"], fi=norm["first"][:1], c2=c("dob_finit"))
            sw = _swap_dob(norm["dob"])
            if sw:
                parts.append("(SELECT record_id FROM source_record WHERE dob = %(dobsw)s AND left(first_norm, 1) = %(fi)s LIMIT %(c3)s)")
                params.update(dobsw=sw, c3=c("dobswap_finit"))
        if norm["phone"]:
            parts.append("(SELECT record_id FROM source_record WHERE right(phone_norm, 7) = %(ph7)s AND phone_norm <> '' LIMIT %(c4)s)")
            params.update(ph7=norm["phone"][-7:], c4=c("phone7"))
        if len(norm["ins_digits"]) >= 4:
            parts.append("(SELECT record_id FROM source_record WHERE right(ins_digits, 4) = %(ins4)s AND length(ins_digits) >= 4 LIMIT %(c5)s)")
            params.update(ins4=norm["ins_digits"][-4:], c5=c("ins4"))
        if norm["first_sdx"] and norm["last_sdx"]:
            parts.append("(SELECT record_id FROM source_record WHERE first_sdx = %(fsdx)s AND last_sdx = %(lsdx2)s LIMIT %(c6)s)")
            params.update(fsdx=norm["first_sdx"], lsdx2=norm["last_sdx"], c6=c("name_phon"))
            if norm["dob_year"]:
                lo, hi = sorted([norm["first_sdx"], norm["last_sdx"]])
                parts.append("(SELECT record_id FROM source_record WHERE LEAST(first_sdx, last_sdx) = %(lo)s AND GREATEST(first_sdx, last_sdx) = %(hi)s AND dob_year = %(year2)s LIMIT %(c7)s)")
                params.update(lo=lo, hi=hi, year2=int(norm["dob_year"]), c7=c("swapname_year"))
        if norm["house_no"] and norm["street_name"]:
            parts.append("(SELECT record_id FROM source_record WHERE house_no = %(hn)s AND street_name = %(sn)s LIMIT %(c8)s)")
            params.update(hn=norm["house_no"], sn=norm["street_name"], c8=c("addr"))
        if norm["email"]:
            parts.append("(SELECT record_id FROM source_record WHERE email_norm = %(em)s AND email_norm <> '' LIMIT %(c9)s)")
            params.update(em=norm["email"], c9=c("email"))
        if norm["dob"] and norm["last_sdx"]:
            parts.append("(SELECT record_id FROM source_record WHERE last_sdx = %(lsdx3)s AND extract(month FROM dob)::int = %(mo)s AND extract(day FROM dob)::int = %(dy)s AND dob IS NOT NULL LIMIT %(c10)s)")
            params.update(lsdx3=norm["last_sdx"], mo=int(norm["dob"][5:7]), dy=int(norm["dob"][8:10]), c10=c("lastcanon_dobmd"))
        if norm["first"] and norm["last"]:
            parts.append("(SELECT record_id FROM source_record WHERE name_norm %% %(nm)s ORDER BY name_norm <-> %(nm)s LIMIT 30)")
            params.update(nm=f"{norm['first']} {norm['last']}")
        if not parts:
            return None, None
        sql = ("WITH c AS (" + " UNION ".join(parts) + ") "
               "SELECT s.*, re.entity_id FROM c JOIN source_record s USING (record_id) "
               "JOIN record_entity re USING (record_id)")
        return sql, params

    def candidates(self, norm: dict) -> list[dict]:
        sql, params = self.candidate_sql(norm)
        if sql is None:
            return []
        with self._lock:
            rows = self.conn.execute(sql, params).fetchall()
            self.conn.rollback()
        inv = {v: k for k, v in COLMAP.items()}
        out = []
        for r in rows:
            d = {inv[c]: r[c] for c in inv if c in r}
            d["dob"] = r["dob"].isoformat() if r["dob"] else ""
            d["record_date"] = r["record_date"].isoformat()
            d["gender"] = (r["gender"] or "").strip()
            d["record_id"], d["entity_id"] = r["record_id"], r["entity_id"]
            out.append(d)
        return out

    def add_record(self, record_id: int, raw: dict, norm: dict, entity_id: int, score: float,
                   decision: str, model_version: str, batch: str = "live"):
        with self._lock, self.conn.transaction():
            self._insert_source_record(record_id, raw, norm, batch)
            self.conn.execute(
                "INSERT INTO record_entity (record_id, entity_id, match_score, decision, model_version) "
                "VALUES (%s, %s, %s, %s, %s)", (record_id, entity_id, float(score), decision, model_version))

    def _insert_source_record(self, record_id, raw, norm, batch):
        cols = ["record_id", "source", "source_key", "batch", "record_date", "raw"] + \
               [c for k, c in COLMAP.items() if c not in ("source", "record_date")]
        vals = [record_id, int(norm["src"]), str(raw.get("source_key", record_id)), batch,
                norm["record_date"] or dt.date.today().isoformat(), json.dumps(raw)]
        for k, c in COLMAP.items():
            if c in ("source", "record_date"):
                continue
            v = norm[k]
            vals.append(None if (c == "dob" and not v) else (int(v) if c == "dob_year" else v))
        ph = ", ".join(["%s"] * len(cols))
        self.conn.execute(f"INSERT INTO source_record ({', '.join(cols)}) VALUES ({ph})", vals)

    def add_review(self, a: int, b: int, score: float, reasons: list[str], kind: str, model_version: str):
        if a == b:
            return
        a, b = min(a, b), max(a, b)
        with self._lock, self.conn.transaction():
            self.conn.execute(
                "INSERT INTO review_queue (record_id_a, record_id_b, score, reasons, kind, model_version) "
                "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (record_id_a, record_id_b) DO NOTHING",
                (a, b, float(score), reasons, kind, model_version))

    def entity_records(self, entity_id: int) -> list[int]:
        with self._lock:
            rows = self.conn.execute("SELECT record_id FROM record_entity WHERE entity_id = %s ORDER BY record_id",
                                     (entity_id,)).fetchall()
            self.conn.rollback()
        return [r["record_id"] for r in rows]

    def next_record_id(self) -> int:
        with self._lock:
            v = self.conn.execute("SELECT coalesce(max(record_id), 0) + 1 AS n FROM source_record").fetchone()["n"]
            self.conn.rollback()
        return v


# --------------------------------------------------------------------------- review / entity ops
def _mem_list_reviews(self, status: str = "pending", limit: int = 50):
    with self._lock:
        out = [{"review_id": i + 1, "record_id_a": r["a"], "record_id_b": r["b"], "score": r["score"], "reasons": r["reasons"],
                "kind": r["kind"], "status": r["status"], "model_version": r["model_version"]}
               for i, r in enumerate(self.reviews) if status in ("all", r["status"])]
    out.sort(key=lambda r: abs(r["score"] - 0.5))
    return out[:limit]


def _mem_resolve_review(self, review_id: int, resolution: str) -> dict:
    with self._lock:
        if not (1 <= review_id <= len(self.reviews)):
            raise KeyError(review_id)
        r = self.reviews[review_id - 1]
        if r["status"] != "pending":
            raise ValueError("review already resolved")
        ea, eb = self.entity_of[r["a"]], self.entity_of[r["b"]]
        action = "none"
        if resolution == "match" and ea != eb:
            src, dst = (ea, eb) if len(self.members[ea]) <= len(self.members[eb]) else (eb, ea)
            for rid in self.members.pop(src):
                self.entity_of[rid] = dst
                self.links[rid]["entity_id"], self.links[rid]["decision"] = dst, "manual_merge"
                self.members[dst].append(rid)
            action = f"merged entity {src} into {dst}"
        elif resolution == "distinct" and ea == eb:
            new = self.new_entity()
            self.members[ea].remove(r["b"])
            self.entity_of[r["b"]] = new
            self.members[new].append(r["b"])
            self.links[r["b"]]["entity_id"], self.links[r["b"]]["decision"] = new, "manual_split"
            action = f"record {r['b']} split into new entity {new}"
        r["status"] = "confirmed_match" if resolution == "match" else "confirmed_distinct"
        return {"review_id": review_id, "status": r["status"], "action": action}


def _mem_get_entity(self, entity_id: int):
    with self._lock:
        ids = list(self.members.get(entity_id, []))
        return [{"record_id": i, **{k: self.recs[i][k] for k in ("first", "last", "dob", "phone", "street", "src")}} for i in ids]


MemoryStore.list_reviews = _mem_list_reviews
MemoryStore.resolve_review = _mem_resolve_review
MemoryStore.get_entity = _mem_get_entity


def _pg_list_reviews(self, status: str = "pending", limit: int = 50):
    with self._lock:
        q = ("SELECT review_id, record_id_a, record_id_b, score, reasons, kind, status, model_version FROM review_queue "
             "WHERE (%s = 'all' OR status = %s) ORDER BY abs(score - 0.5) LIMIT %s")
        rows = self.conn.execute(q, (status, status, limit)).fetchall()
        self.conn.rollback()
    return rows


def _pg_resolve_review(self, review_id: int, resolution: str) -> dict:
    with self._lock, self.conn.transaction():
        r = self.conn.execute("SELECT * FROM review_queue WHERE review_id = %s FOR UPDATE", (review_id,)).fetchone()
        if r is None:
            raise KeyError(review_id)
        if r["status"] != "pending":
            raise ValueError("review already resolved")
        ent = {x["record_id"]: x["entity_id"] for x in self.conn.execute(
            "SELECT record_id, entity_id FROM record_entity WHERE record_id IN (%s, %s)", (r["record_id_a"], r["record_id_b"])).fetchall()}
        ea, eb = ent[r["record_id_a"]], ent[r["record_id_b"]]
        action = "none"
        if resolution == "match" and ea != eb:
            na = self.conn.execute("SELECT count(*) AS n FROM record_entity WHERE entity_id = %s", (ea,)).fetchone()["n"]
            nb = self.conn.execute("SELECT count(*) AS n FROM record_entity WHERE entity_id = %s", (eb,)).fetchone()["n"]
            src, dst = (ea, eb) if na <= nb else (eb, ea)
            moved = self.conn.execute("SELECT merge_entities(%s, %s)", (src, dst)).fetchone()["merge_entities"]
            action = f"merged entity {src} into {dst} ({moved} records)"
        elif resolution == "distinct" and ea == eb:
            new = self.conn.execute("SELECT unmerge_record(%s)", (r["record_id_b"],)).fetchone()["unmerge_record"]
            action = f"record {r['record_id_b']} split into new entity {new}"
        status = "confirmed_match" if resolution == "match" else "confirmed_distinct"
        self.conn.execute("UPDATE review_queue SET status = %s, resolved_at = now() WHERE review_id = %s", (status, review_id))
        return {"review_id": review_id, "status": status, "action": action}


def _pg_get_entity(self, entity_id: int):
    with self._lock:
        e = self.conn.execute("SELECT entity_id, status, merged_into FROM entity WHERE entity_id = %s", (entity_id,)).fetchone()
        if e is None:
            self.conn.rollback()
            return None
        rows = self.conn.execute(
            "SELECT s.record_id, s.source AS src, s.first_norm AS first, s.last_norm AS last, s.dob::text AS dob, s.phone_norm AS phone, "
            "s.street_norm AS street, re.match_score, re.decision, re.model_version FROM record_entity re JOIN source_record s USING (record_id) "
            "WHERE re.entity_id = %s ORDER BY s.record_id", (entity_id,)).fetchall()
        self.conn.rollback()
    return rows


PgStore.list_reviews = _pg_list_reviews
PgStore.resolve_review = _pg_resolve_review
PgStore.get_entity = _pg_get_entity
