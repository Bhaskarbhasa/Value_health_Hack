"""Multi-pass blocking: candidate pairs without ever comparing all-vs-all.

Each *pass* emits one or more string keys per record; records sharing a key become
candidate pairs. A true match is found if ANY pass catches it, so passes are chosen to
fail on different noise (typo'd surname, swapped DD/MM, missing DOB, changed address,
swapped name parts, ...). Oversized blocks (cap) are skipped by that pass only.

The same `record_keys` function is used by the batch pipeline, the in-memory
incremental index and the PostgreSQL loader (keys are persisted/queried as columns),
so batch and online behaviour cannot drift apart.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# pass name -> (cap on block size). Caps keep worst-case work bounded for common names.
PASSES: dict[str, int] = {
    "sdxlast_year": 300,      # phonetic surname + birth year      (typo'd names)
    "dob_finit": 400,         # exact DOB + first initial          (surname change, typo'd surname)
    "dobswap_finit": 400,     # DOB with day/month swapped         (swapped DD/MM)
    "phone7": 60,             # last 7 phone digits                (households share -> small blocks)
    "ins4": 60,               # last 4 visible insurance digits
    "name_phon": 150,         # phonetic first + phonetic last     (missing / wrong DOB)
    "addr": 60,               # house number + street name         (families, old address match)
    "swapname_year": 200,     # unordered name pair + birth year   (first/last swapped)
    "email": 30,              # e-mail address (source 5)
    "lastcanon_dobmd": 300,   # surname + birth month/day          (DOB year typo)
}


def _swap_dob(dob: str) -> str:
    """'YYYY-MM-DD' -> 'YYYY-DD-MM' when it is a valid swap, else ''."""
    if len(dob) != 10:
        return ""
    y, m, d = dob[:4], dob[5:7], dob[8:]
    if int(d) <= 12 and d != m:
        return f"{y}-{d}-{m}"
    return ""


def record_keys(n: dict) -> dict[str, list[str]]:
    """Blocking keys for ONE normalised record (dict of canonical fields)."""
    keys: dict[str, list[str]] = {}
    first, last = n["first"], n["last"]
    dob, year = n["dob"], n["dob_year"]
    fi = first[:1]
    if n["last_sdx"] and year:
        keys["sdxlast_year"] = [f"{n['last_sdx']}|{year}"]
    if dob and fi:
        keys["dob_finit"] = [f"{dob}|{fi}"]
        sw = _swap_dob(dob)
        if sw:
            keys["dobswap_finit"] = [f"{sw}|{fi}"]
        # record's own dob also reachable from the *other* side's swap
        keys["dobswap_finit"] = keys.get("dobswap_finit", []) + [f"{dob}|{fi}"]
    ph = n["phone"]
    if ph:
        keys["phone7"] = [ph[-7:]]
    ins = n["ins_digits"]
    if len(ins) >= 4:
        keys["ins4"] = [ins[-4:]]
    if n["first_sdx"] and n["last_sdx"]:
        keys["name_phon"] = [f"{n['first_sdx']}|{n['last_sdx']}"]
        pair = sorted([n["first_sdx"], n["last_sdx"]])
        if year:
            keys["swapname_year"] = [f"{pair[0]}|{pair[1]}|{year}"]
    if n["house_no"] and n["street_name"]:
        keys["addr"] = [f"{n['house_no']}|{n['street_name']}"]
    if n["email"]:
        keys["email"] = [n["email"]]
    if last and dob:
        keys["lastcanon_dobmd"] = [f"{n['last_sdx']}|{dob[5:]}"]
    return keys


def keys_frame(norm: pd.DataFrame) -> pd.DataFrame:
    """Long frame (pass, key, pos) where pos is the row position in `norm`."""
    rows_pass, rows_key, rows_pos = [], [], []
    recs = norm.to_dict("records")
    for pos, r in enumerate(recs):
        for p, ks in record_keys(r).items():
            for k in ks:
                rows_pass.append(p)
                rows_key.append(k)
                rows_pos.append(pos)
    return pd.DataFrame({"pass": rows_pass, "key": rows_key, "pos": np.asarray(rows_pos, dtype=np.int64)})


def _pairs_from_groups(pos_sorted: np.ndarray, starts: np.ndarray, sizes: np.ndarray) -> np.ndarray:
    """All within-group pairs (a<b by position) as int64 codes a<<32|b, vectorised by group size."""
    out = []
    for s in np.unique(sizes):
        if s < 2:
            continue
        g_starts = starts[sizes == s]
        idx = g_starts[:, None] + np.arange(s)[None, :]
        m = pos_sorted[idx]                                  # (groups, s)
        iu, ju = np.triu_indices(s, k=1)
        a = m[:, iu].ravel()
        b = m[:, ju].ravel()
        lo, hi = np.minimum(a, b), np.maximum(a, b)
        out.append((lo.astype(np.int64) << 32) | hi.astype(np.int64))
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


def candidate_pairs(norm: pd.DataFrame, passes: dict[str, int] | None = None, return_by_pass: bool = False):
    """Return (pos_a, pos_b) arrays (positions into `norm`), unique, a<b."""
    passes = passes or PASSES
    kf = keys_frame(norm)
    by_pass: dict[str, np.ndarray] = {}
    for p, cap in passes.items():
        sub = kf[kf["pass"] == p]
        if sub.empty:
            by_pass[p] = np.empty(0, dtype=np.int64)
            continue
        sub = sub.drop_duplicates(["key", "pos"]).sort_values("key", kind="stable")
        keys = sub["key"].to_numpy()
        pos = sub["pos"].to_numpy()
        change = np.flatnonzero(np.r_[True, keys[1:] != keys[:-1]])
        sizes = np.diff(np.r_[change, len(keys)])
        ok = (sizes >= 2) & (sizes <= cap)
        by_pass[p] = _pairs_from_groups(pos, change[ok], sizes[ok])
    allp = np.unique(np.concatenate(list(by_pass.values()))) if by_pass else np.empty(0, dtype=np.int64)
    a, b = (allp >> 32).astype(np.int64), (allp & 0xFFFFFFFF).astype(np.int64)
    if return_by_pass:
        return a, b, by_pass
    return a, b


def blocking_report(n_records: int, n_pairs: int, true_pairs: set | None = None, cand_codes: np.ndarray | None = None):
    total = n_records * (n_records - 1) // 2
    rep = {"records": n_records, "candidate_pairs": int(n_pairs), "all_pairs": int(total),
           "reduction_ratio": 1 - n_pairs / total if total else 0.0}
    return rep
