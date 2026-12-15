"""Core matching logic: blocking, features, rules, clustering constraint, metrics, reasons."""
import random
import string
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from pm.blocking import candidate_pairs
from pm.cluster import connected_components, constrained_clusters
from pm.features import NameStats, pair_features
from pm.metrics import pairwise_prf
from pm.model import Matcher
from pm.normalize import normalize_frame
from pm.review import pair_reasons
from pm.rules import rule_prob


def frame(rows):
    base = dict(source=1, full_name="", first_name="", last_name="", dob_raw="", sex_raw="", phone_raw="",
                address_raw="", city="", state="", zip="", insurance_raw="", email="", record_date="2024-01-01", batch="base")
    df = pd.DataFrame([{**base, "record_id": i + 1, **r} for i, r in enumerate(rows)])
    return normalize_frame(df)


STATS = NameStats({}, {}, 1000)


def score(rows):
    n = frame(rows)
    F = pair_features(n, np.array([0]), np.array([1]), STATS)
    return F, float(rule_prob(F)[0])


JOHN = dict(first_name="John", last_name="Smith", dob_raw="1985-03-04", sex_raw="M", phone_raw="(555) 123-4567",
            address_raw="12 Maple Street", city="Springfield", zip="62704", insurance_raw="XXXX345678")


def test_same_person_with_typo_and_nickname_scores_high():
    _, p = score([JOHN, {**JOHN, "first_name": "Jon", "last_name": "Smyth"}])
    assert p > 0.9


def test_nickname_feature():
    F, _ = score([{**JOHN, "first_name": "Robert"}, {**JOHN, "first_name": "Bob"}])
    assert F["f_nick"].iloc[0] == 1.0


def test_swapped_day_month_recognised():
    F, p = score([JOHN, {**JOHN, "dob_raw": "1985-04-03"}])
    assert F["dob_swap"].iloc[0] == 1.0 and p > 0.8


def test_swapped_name_parts():
    F, _ = score([JOHN, {**JOHN, "first_name": "Smith", "last_name": "John"}])
    assert F["name_swap_sim"].iloc[0] > 0.95 and F["name_swap_gain"].iloc[0] > 0.3


MODEL = Path(__file__).resolve().parents[1] / "models" / "matcher.joblib"
needs_model = pytest.mark.skipif(not MODEL.exists(), reason="trained model artifact not present (run scripts/train.py)")


def model_p(rows):
    m = Matcher.load(MODEL)
    n = frame(rows)
    F = pair_features(n, np.array([0]), np.array([1]), m.stats)
    return F, float(m.predict(F)[0])


@needs_model
def test_twins_are_kept_apart_by_the_model():
    twin = {**JOHN, "first_name": "Jack", "insurance_raw": "XXXX345679"}
    F, p = model_p([{**JOHN, "first_name": "Jacob"}, twin])
    assert F["ins_policy_eq"].iloc[0] == 1.0 and F["ins_dep_eq"].iloc[0] == 0.0
    assert p < 0.5


@needs_model
def test_jr_sr_kept_apart_by_the_model():
    F, p = model_p([{**JOHN, "last_name": "Smith Jr", "dob_raw": "2010-05-05"}, {**JOHN, "last_name": "Smith Sr"}])
    assert F["suffix_conflict"].iloc[0] == 1.0 and p < 0.3


@needs_model
def test_model_links_obvious_duplicate():
    _, p = model_p([JOHN, {**JOHN, "first_name": "Jon", "phone_raw": "", "address_raw": "99 Other Rd", "city": "", "zip": ""}])
    assert p > 0.8


def test_missing_fields_are_neutral_nan():
    F, _ = score([JOHN, {**JOHN, "phone_raw": "", "insurance_raw": ""}])
    assert np.isnan(F["phone_eq"].iloc[0]) and np.isnan(F["ins_eq"].iloc[0])


def test_blocking_finds_typo_pair_and_prunes_the_rest():
    rows = [JOHN, {**JOHN, "last_name": "Smyth", "phone_raw": "", "address_raw": ""}]
    rnd = random.Random(0)
    word = lambda: "".join(rnd.choice(string.ascii_lowercase) for _ in range(rnd.randint(4, 8))).capitalize()  # noqa: E731
    rows += [dict(first_name=word(), last_name=word(), dob_raw=f"19{rnd.randint(40, 99)}-{rnd.randint(1, 12):02d}-{rnd.randint(1, 28):02d}") for _ in range(300)]
    n = frame(rows)
    a, b = candidate_pairs(n)
    assert (0, 1) in set(zip(a.tolist(), b.tolist()))
    assert len(a) < 0.05 * len(n) * (len(n) - 1) / 2          # nowhere near all-vs-all


def test_constrained_clustering_blocks_chain_with_veto():
    # A-B strong, B-C strong, but A-C is a confident NON-match: connected components merges all three,
    # the constrained algorithm must not.
    a = np.array([0, 1, 0]); b = np.array([1, 2, 2]); p = np.array([0.95, 0.9, 0.01])
    cc = connected_components(3, a, b, p, 0.5)
    assert len(set(cc)) == 1
    lab, conflicts = constrained_clusters(3, a, b, p, 0.5, 0.05, 0.4, True)
    assert len(set(lab)) == 2 and len(conflicts) == 1 and conflicts[0]["reason"] == "veto"


def test_pairwise_metric_exact():
    truth = pd.Series(["a", "a", "a", "b", "b", "c"])
    pred = pd.Series([1, 1, 2, 3, 3, 3])          # pairs: pred {01, 34, 35, 45}, true {01,02,12,34}
    r = pairwise_prf(pred, truth)
    assert (r["tp_pairs"], r["pred_pairs"], r["true_pairs"]) == (2, 4, 4)
    assert abs(r["f1"] - 0.5) < 1e-9


def test_review_reasons_never_empty_and_name_the_lookalike():
    twin = {**JOHN, "first_name": "Jack"}
    n = frame([{**JOHN, "first_name": "Jacob"}, twin])
    F = pair_features(n, np.array([0]), np.array([1]), STATS)
    reasons = pair_reasons(F.iloc[0], 0.5)
    assert reasons and any(r.startswith("TWIN_SUSPECT") for r in reasons)
    assert pair_reasons(pd.Series(dtype=float), 0.4)          # fallback reason still present
