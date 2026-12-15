"""Human-readable reasons for routing a pair to the review queue (never empty)."""
from __future__ import annotations

import numpy as np
import pandas as pd


def _v(F: pd.Series, k):
    x = F.get(k, np.nan)
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def pair_reasons(F: pd.Series, p: float, top_contrib: list[tuple[str, float]] | None = None) -> list[str]:
    """Rule-derived reason codes from the pair's feature row. Each code is self-explanatory
    and tied to a lookalike/uncertainty pattern the pipeline is known to find hard."""
    r: list[str] = []
    dob_eq, dob_swap, dob_ed = _v(F, "dob_eq"), _v(F, "dob_swap"), _v(F, "dob_ed")
    l_exact, f_jw, f_nick = _v(F, "l_exact"), _v(F, "f_jw"), _v(F, "f_nick")
    house, phone, ins_pol, ins_dep = _v(F, "house_eq"), _v(F, "phone_eq"), _v(F, "ins_policy_eq"), _v(F, "ins_dep_eq")
    first_differs = (f_jw is not None and f_jw < 0.88 and not f_nick)
    if dob_eq == 1 and l_exact == 1 and first_differs and (house == 1 or phone == 1 or ins_pol == 1):
        r.append("TWIN_SUSPECT: same surname, DOB and household but different first name")
    if _v(F, "suffix_conflict") == 1:
        r.append("SUFFIX_CONFLICT: Jr/Sr (or II/III) differs - likely parent and child")
    elif (l_exact == 1 and f_jw is not None and f_jw > 0.95 and (_v(F, "dob_year_diff") or 0) >= 15):
        r.append("GENERATIONAL_PAIR: same name, birth years >=15 apart (Jr/Sr or namesake relative)")
    if dob_swap == 1:
        r.append("DOB_DAY_MONTH_SWAPPED: DOBs differ only by swapped day and month")
    elif dob_eq == 0 and (dob_ed or 9) <= 2:
        r.append("DOB_NEAR_MISS: DOBs differ by a single digit (typo?)")
    elif dob_eq == 0:
        r.append("DOB_CONFLICT: dates of birth disagree")
    if (house == 1 or phone == 1) and dob_eq == 0 and l_exact == 1:
        r.append("SAME_HOUSEHOLD_DIFFERENT_DOB: shared address/phone, relative or same person with bad DOB")
    if ins_pol == 1 and ins_dep == 0:
        r.append("INSURANCE_DEPENDENT_DIFFERS: same policy, different dependent code - family member")
    if _v(F, "gender_eq") == 0:
        r.append("GENDER_CONFLICT")
    if _v(F, "name_swap_gain") is not None and (_v(F, "name_swap_gain") or 0) > 0.3 and (_v(F, "name_swap_sim") or 0) > 0.9:
        r.append("NAME_PARTS_SWAPPED: first and last name appear transposed")
    if f_nick == 1 and f_jw is not None and f_jw < 0.8:
        r.append("NICKNAME_MATCH: first names differ but are known nickname forms")
    if (_v(F, "last_rarity") or 9) < 4.0 and l_exact == 1:
        r.append("COMMON_SURNAME: shared surname carries little evidence")
    if (_v(F, "n_missing") or 0) >= 3:
        r.append("SPARSE_RECORDS: most identifying fields missing on one side")
    if house == 0 and phone in (0, None) and (_v(F, "ins_eq") in (0, None)):
        r.append("NO_CONTACT_OVERLAP: no shared address, phone or insurance")
    if top_contrib:
        r.append("MODEL_DRIVERS: " + ", ".join(f"{k}({v:+.1f})" for k, v in top_contrib))
    if not r:
        r.append("MODEL_UNCERTAIN: score %.2f is inside the review band" % p)
    return r


def top_contributions(contrib_row: np.ndarray, names: list[str], k: int = 3) -> list[tuple[str, float]]:
    c = contrib_row[:-1]
    idx = np.argsort(-np.abs(c))[:k]
    return [(names[i], float(c[i])) for i in idx]


def build_review_queue(norm: pd.DataFrame, ia, ib, F: pd.DataFrame, p, labels, conflicts, matcher, max_items: int | None = None) -> pd.DataFrame:
    """Batch review queue: (1) pairs whose probability is inside [review_lo, link) -> uncertain,
    (2) merges the clustering refused (veto / low mean) -> blocked_merge. Reasons always non-empty."""
    th = matcher.thresholds
    sel = np.flatnonzero((p >= th["review_lo"]) & (p < th["link"]))
    rows = []
    contrib = matcher.contrib(F.iloc[sel]) if len(sel) else None
    rid = norm["record_id"].to_numpy()
    for k, i in enumerate(sel):
        tc = top_contributions(contrib[k], matcher.feature_names)
        rows.append((int(rid[ia[i]]), int(rid[ib[i]]), float(p[i]), "uncertain_pair", pair_reasons(F.iloc[i], float(p[i]), tc)))
    if conflicts:
        key = {(int(a), int(b)): j for j, (a, b) in enumerate(zip(ia, ib))}
        for c in conflicts:
            a, b = c["a"], c["b"]
            j = key.get((min(a, b), max(a, b)))
            rs = []
            if j is not None:
                rs = pair_reasons(F.iloc[j], float(p[j]))
            why = ("CONSTRAINT_BLOCKED: merge refused because a member pair scores %.2f (veto)" % c["min_cross"]) if c["reason"] == "veto" \
                else ("CONSTRAINT_BLOCKED: mean pair score across the two groups is only %.2f" % c["mean_cross"])
            rows.append((int(rid[a]), int(rid[b]), float(c["p"]), "blocked_merge", [why] + rs))
    q = pd.DataFrame(rows, columns=["record_id_a", "record_id_b", "score", "kind", "reasons"])
    if len(q):
        q["record_id_a"], q["record_id_b"] = q[["record_id_a", "record_id_b"]].min(axis=1), q[["record_id_a", "record_id_b"]].max(axis=1)
        q = q.drop_duplicates(["record_id_a", "record_id_b"]).sort_values("score", key=lambda s: (s - 0.5).abs()).reset_index(drop=True)
    return q.head(max_items) if max_items else q
