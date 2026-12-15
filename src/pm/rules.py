"""Level 1: transparent rule/weight scorer (Fellegi-Sunter-style evidence sum).

Weights are hand-set from domain reasoning (NOT tuned on test): agreement on a rare,
stable field adds evidence, disagreement on a stable field subtracts it, and a missing
field is neutral. Also serves as the interpretable baseline the ML model must beat.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

RULE_VERSION = "rules-v1"


def rule_score(F: pd.DataFrame) -> np.ndarray:
    z = lambda c: np.nan_to_num(F[c].to_numpy(dtype=float), nan=0.0)  # noqa: E731
    present = lambda c: ~np.isnan(F[c].to_numpy(dtype=float))          # noqa: E731
    s = np.full(len(F), -7.0)
    # name
    s += np.where(present("f_jw"), (z("f_jw") - 0.80) * 8, 0)
    s += np.where(present("f_nick"), 2.5 * z("f_nick"), 0)
    s += np.where(present("l_jw"), (z("l_jw") - 0.80) * 12, 0)
    s += 0.6 * z("last_rarity") * z("l_exact") / 5
    s += 1.5 * (z("name_swap_sim") > 0.9) * (z("name_swap_gain") > 0.3)
    s -= 2.0 * (z("suffix_conflict") == 1)
    # dob
    s += np.where(z("dob_eq") == 1, 4.5, 0)
    s += np.where(z("dob_swap") == 1, 3.0, 0)
    s += np.where((z("dob_ed") == 1) & (z("dob_eq") == 0), 2.5, 0)
    s += np.where(present("dob_eq") & (z("dob_eq") == 0) & (z("dob_swap") == 0) & (z("dob_ed") > 1), -4.0, 0)
    # contact
    s += np.where(z("phone_eq") == 1, 2.2, 0)
    s += np.where((z("house_eq") == 1) & (z("street_jw") > 0.9), 2.0, 0)
    s += np.where(z("zip_eq") == 1, 0.6, 0)
    # insurance: same policy + same dependent code = same person; same policy, other dep = relative
    s += np.where(z("ins_eq") == 1, 3.5, 0)
    s -= np.where((z("ins_policy_eq") == 1) & (z("ins_dep_eq") == 0), 2.5, 0)
    # gender
    s -= np.where(present("gender_eq") & (z("gender_eq") == 0), 2.5, 0)
    s += 3.0 * z("email_eq")
    return s


def rule_prob(F: pd.DataFrame) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-rule_score(F)))
