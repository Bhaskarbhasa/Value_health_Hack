"""Pairwise similarity features (vectorised over candidate pairs).

Inputs: a normalised frame `n` and position arrays (ia, ib). Missing values are NaN
(LightGBM treats NaN as "unknown", which is exactly the semantics we want: a missing
phone is neither evidence for nor against a match).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from rapidfuzz import process
from rapidfuzz.distance import JaroWinkler, Levenshtein

from .nicknames import canonical_candidates

NAN = np.nan


class NameStats:
    """Name frequencies from the TRAIN split (log-rarity is more informative than raw equality:
    matching on 'Zyzzyx' is stronger evidence than matching on 'Smith')."""

    def __init__(self, first_counts: dict, last_counts: dict, n: int):
        self.f, self.l, self.n = first_counts, last_counts, max(n, 1)

    @classmethod
    def fit(cls, norm: pd.DataFrame) -> "NameStats":
        return cls(norm["first_canon"].value_counts().to_dict(), norm["last"].value_counts().to_dict(), len(norm))

    def first_rarity(self, s: pd.Series) -> np.ndarray:
        return np.log(self.n / (1 + s.map(self.f).fillna(0).to_numpy(dtype=float)))

    def last_rarity(self, s: pd.Series) -> np.ndarray:
        return np.log(self.n / (1 + s.map(self.l).fillna(0).to_numpy(dtype=float)))


def _sim(a, b, scorer, dtype=np.float32):
    # thread-pool start-up dominates for a handful of pairs (online linking), so go parallel only for batches
    return process.cpdist(a, b, scorer=scorer, dtype=dtype, workers=-1 if len(a) > 20000 else 1).astype(np.float32)


def _col(n, name, idx):
    return n[name].to_numpy()[idx]


def _nick_match(fa: np.ndarray, fb: np.ndarray) -> np.ndarray:
    cache: dict = {}
    out = np.zeros(len(fa), dtype=np.float32)
    for i, (x, y) in enumerate(zip(fa, fb)):
        if not x or not y:
            out[i] = NAN
            continue
        k = (x, y) if x <= y else (y, x)
        v = cache.get(k)
        if v is None:
            v = float(bool(canonical_candidates(x) & canonical_candidates(y)))
            cache[k] = v
        out[i] = v
    return out


def pair_features(n: pd.DataFrame, ia: np.ndarray, ib: np.ndarray, stats: NameStats) -> pd.DataFrame:
    """Compute the feature matrix for pairs (ia[k], ib[k]) of rows of `n`."""
    F: dict[str, np.ndarray] = {}
    g = lambda name, idx: _col(n, name, idx)  # noqa: E731
    fa, fb = g("first", ia), g("first", ib)
    la, lb = g("last", ia), g("last", ib)
    f_miss = (fa == "") | (fb == "")
    l_miss = (la == "") | (lb == "")

    def masked(x, miss):
        x = x.astype(np.float32).copy()
        x[miss] = NAN
        return x

    # ---- names
    F["f_jw"] = masked(_sim(fa, fb, JaroWinkler.similarity), f_miss)
    F["l_jw"] = masked(_sim(la, lb, JaroWinkler.similarity), l_miss)
    F["f_ed"] = masked(_sim(fa, fb, Levenshtein.distance), f_miss)
    F["l_ed"] = masked(_sim(la, lb, Levenshtein.distance), l_miss)
    F["f_lev"] = masked(_sim(fa, fb, Levenshtein.normalized_similarity), f_miss)
    F["l_lev"] = masked(_sim(la, lb, Levenshtein.normalized_similarity), l_miss)
    F["f_exact"] = masked((fa == fb).astype(np.float32), f_miss)
    F["l_exact"] = masked((la == lb).astype(np.float32), l_miss)
    F["f_nick"] = _nick_match(fa, fb)
    pre = np.array([bool(x) and bool(y) and (x.startswith(y) or y.startswith(x)) for x, y in zip(fa, fb)])
    F["f_prefix"] = masked(pre.astype(np.float32), f_miss)
    F["f_init_eq"] = masked((np.array([x[:1] for x in fa]) == np.array([y[:1] for y in fb])).astype(np.float32), f_miss)
    for c in ("first_sdx", "last_sdx", "first_mph", "last_mph", "last_ns"):
        x, y = g(c, ia), g(c, ib)
        F[c.replace("first", "f").replace("last", "l") + "_eq"] = masked((x == y).astype(np.float32), (x == "") | (y == ""))
    # swapped name parts: first<->last cross similarity
    cross1 = _sim(fa, lb, JaroWinkler.similarity)
    cross2 = _sim(la, fb, JaroWinkler.similarity)
    swap = np.minimum(cross1, cross2)
    F["name_swap_sim"] = masked(swap, f_miss | l_miss)
    straight = np.minimum(F["f_jw"], F["l_jw"])
    F["name_swap_gain"] = swap - np.nan_to_num(straight, nan=0.0)
    full_a = np.char.add(np.char.add(fa.astype(str), " "), la.astype(str))
    full_b = np.char.add(np.char.add(fb.astype(str), " "), lb.astype(str))
    F["full_jw"] = masked(_sim(full_a, full_b, JaroWinkler.similarity), f_miss & l_miss)
    ma, mb = g("middle", ia), g("middle", ib)
    both_m = (ma != "") & (mb != "")
    F["mid_agree"] = np.where(both_m, (ma == mb).astype(np.float32), NAN).astype(np.float32)
    sa, sb = g("suffix", ia), g("suffix", ib)
    F["suffix_conflict"] = np.where((sa != "") & (sb != ""), (sa != sb).astype(np.float32),
                                    np.where((sa != "") | (sb != ""), 0.5, 0.0)).astype(np.float32)
    fr, lr = stats.first_rarity(n["first_canon"]), stats.last_rarity(n["last"])
    F["first_rarity"] = np.maximum(fr[ia], fr[ib]).astype(np.float32)
    F["last_rarity"] = np.maximum(lr[ia], lr[ib]).astype(np.float32)

    # ---- DOB
    da, db = g("dob", ia), g("dob", ib)
    d_miss = (da == "") | (db == "")
    ya, yb = g("dob_year", ia).astype(np.int32), g("dob_year", ib).astype(np.int32)
    F["dob_eq"] = masked((da == db).astype(np.float32), d_miss)
    F["dob_year_diff"] = masked(np.abs(ya - yb).astype(np.float32), d_miss)
    F["dob_ed"] = masked(_sim(da, db, Levenshtein.distance), d_miss)
    ma_, mb_ = np.array([x[5:7] for x in da]), np.array([x[5:7] for x in db])
    dda, ddb = np.array([x[8:10] for x in da]), np.array([x[8:10] for x in db])
    F["dob_month_eq"] = masked((ma_ == mb_).astype(np.float32), d_miss)
    F["dob_day_eq"] = masked((dda == ddb).astype(np.float32), d_miss)
    F["dob_swap"] = masked(((ma_ == ddb) & (mb_ == dda) & (ya == yb) & (da != db)).astype(np.float32), d_miss)
    F["dob_dayrev"] = masked(((np.array([x[::-1] for x in dda]) == ddb) & (ma_ == mb_) & (ya == yb) & (da != db)).astype(np.float32), d_miss)
    jan1 = ((ma_ == "01") & (dda == "01")) | ((mb_ == "01") & (ddb == "01"))
    F["dob_jan1"] = masked(jan1.astype(np.float32), d_miss)

    # ---- gender
    ga, gb = g("gender", ia), g("gender", ib)
    F["gender_eq"] = masked((ga == gb).astype(np.float32), (ga == "") | (gb == ""))

    # ---- phone
    pa, pb = g("phone", ia), g("phone", ib)
    p_miss = (pa == "") | (pb == "")
    F["phone_eq"] = masked((np.array([x[-7:] for x in pa]) == np.array([x[-7:] for x in pb])).astype(np.float32), p_miss)
    F["phone_ed"] = masked(_sim(np.array([x[-7:] for x in pa]), np.array([x[-7:] for x in pb]), Levenshtein.distance), p_miss)
    F["phone_area_eq"] = np.where(
        np.array([len(x) == 10 for x in pa]) & np.array([len(x) == 10 for x in pb]),
        (np.array([x[:3] for x in pa]) == np.array([x[:3] for x in pb])).astype(np.float32), NAN).astype(np.float32)

    # ---- address
    ha, hb = g("house_no", ia), g("house_no", ib)
    sna, snb = g("street_name", ia), g("street_name", ib)
    a_miss = (sna == "") | (snb == "")
    F["house_eq"] = masked((ha == hb).astype(np.float32), (ha == "") | (hb == ""))
    F["street_jw"] = masked(_sim(sna, snb, JaroWinkler.similarity), a_miss)
    F["street_eq"] = masked((sna == snb).astype(np.float32), a_miss)
    sla, slb = g("street", ia), g("street", ib)
    F["addr_lev"] = masked(_sim(sla, slb, Levenshtein.normalized_similarity), (sla == "") | (slb == ""))
    za, zb = g("zip", ia), g("zip", ib)
    z_miss = (za == "") | (zb == "")
    F["zip_eq"] = masked((za == zb).astype(np.float32), z_miss)
    F["zip3_eq"] = masked((np.array([x[:3] for x in za]) == np.array([x[:3] for x in zb])).astype(np.float32), z_miss)
    ca, cb = g("city", ia), g("city", ib)
    c_miss = (ca == "") | (cb == "")
    F["city_jw"] = masked(_sim(ca, cb, JaroWinkler.similarity), c_miss)
    F["city_eq"] = masked((ca == cb).astype(np.float32), c_miss)

    # ---- insurance: compare the common visible tail; last 2 digits = dependent code
    ina, inb = g("ins_digits", ia), g("ins_digits", ib)
    L = np.minimum([len(x) for x in ina], [len(x) for x in inb])
    i_miss = L == 0
    ta = np.array([x[len(x) - l:] if l else "" for x, l in zip(ina, L)])
    tb = np.array([x[len(x) - l:] if l else "" for x, l in zip(inb, L)])
    F["ins_eq"] = masked((ta == tb).astype(np.float32), i_miss)
    F["ins_ed"] = masked(_sim(ta, tb, Levenshtein.distance), i_miss)
    pol_a = np.array([x[:-2] if len(x) > 2 else "" for x in ta])
    pol_b = np.array([x[:-2] if len(x) > 2 else "" for x in tb])
    dep_a = np.array([x[-2:] if len(x) >= 2 else "" for x in ta])
    dep_b = np.array([x[-2:] if len(x) >= 2 else "" for x in tb])
    pm = i_miss | (L < 4)
    F["ins_policy_eq"] = masked((pol_a == pol_b).astype(np.float32), pm)
    F["ins_dep_eq"] = masked((dep_a == dep_b).astype(np.float32), i_miss | (L < 2))
    F["ins_len"] = masked(L.astype(np.float32), i_miss)

    # ---- email
    ea, eb = g("email", ia), g("email", ib)
    e_miss = (ea == "") | (eb == "")
    F["email_eq"] = masked((ea == eb).astype(np.float32), e_miss)
    F["email_jw"] = masked(_sim(ea, eb, JaroWinkler.similarity), e_miss)

    # ---- meta
    sra, srb = g("src", ia).astype(np.int32), g("src", ib).astype(np.int32)
    F["same_source"] = (sra == srb).astype(np.float32)
    F["src_pair"] = (np.minimum(sra, srb) * 10 + np.maximum(sra, srb)).astype(np.float32)
    rda = pd.to_datetime(pd.Series(g("record_date", ia)), errors="coerce")
    rdb = pd.to_datetime(pd.Series(g("record_date", ib)), errors="coerce")
    F["date_gap_days"] = np.abs((rda - rdb).dt.days.to_numpy(dtype=float)).astype(np.float32)

    # ---- agreement / conflict tallies (trees could learn these, but they sharpen small-data splits)
    agree = sum(np.nan_to_num(F[k], nan=0.0) for k in ("dob_eq", "phone_eq", "house_eq", "zip_eq", "ins_eq", "gender_eq", "email_eq"))
    conflict = sum((F[k] == 0).astype(np.float32) for k in ("dob_eq", "gender_eq", "ins_policy_eq"))
    F["n_agree"] = agree.astype(np.float32)
    F["n_conflict"] = conflict.astype(np.float32)
    F["n_missing"] = sum(np.isnan(F[k]).astype(np.float32) for k in ("dob_eq", "phone_eq", "house_eq", "ins_eq", "gender_eq")).astype(np.float32)
    return pd.DataFrame(F)
