"""Online/incremental linking: attach one new record to existing entities without re-running
the batch. Uses the same blocking keys, features, model and merge constraints as the batch
pipeline (so batch and incremental decisions follow one policy)."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .features import pair_features
from .model import Matcher
from .normalize import normalize_record
from .review import pair_reasons, top_contributions

log = logging.getLogger("pm.linker")


@dataclass
class EntityMatch:
    entity_id: int
    score: float                 # best pair probability to any member
    mean_score: float
    min_score: float
    best_record_id: int
    n_candidates: int
    eligible: bool               # passes link threshold and the veto / mean constraints
    reasons: list = field(default_factory=list)


@dataclass
class LinkResult:
    record_id: int
    entity_id: int | None
    decision: str                # auto | new_entity | scored_only
    score: float
    model_version: str
    matches: list = field(default_factory=list)
    reviews: list = field(default_factory=list)
    n_candidates: int = 0


class Linker:
    def __init__(self, store, matcher: Matcher):
        self.store, self.m = store, matcher

    # ------------------------------------------------------------------ scoring
    def score(self, norm: dict):
        cands = self.store.candidates(norm)
        if not cands:
            return cands, None, np.empty(0), None
        df = pd.DataFrame([norm] + cands)
        for c in ("first", "middle", "last", "suffix", "dob", "gender", "phone", "street", "house_no", "street_name",
                  "city", "state", "zip", "ins_digits", "email", "first_canon", "first_sdx", "last_sdx",
                  "first_mph", "last_mph", "last_ns", "record_date"):
            df[c] = df[c].fillna("").astype(str)
        df["dob_year"] = df["dob_year"].fillna(0).astype(int)
        df["src"] = df["src"].astype(int)
        ib = np.arange(1, len(df))
        ia = np.zeros(len(ib), dtype=np.int64)
        F = pair_features(df, ia, ib, self.m.stats)
        return cands, F, self.m.predict(F), df

    def match(self, norm: dict, top: int = 10, explain: bool = True) -> list[EntityMatch]:
        """Rank candidate entities for a record. Read-only."""
        cands, F, p, _ = self.score(norm)
        if F is None:
            return []
        th = self.m.thresholds
        by_ent: dict[int, list[int]] = {}
        for i, c in enumerate(cands):
            by_ent.setdefault(c["entity_id"], []).append(i)
        out = []
        for e, idx in by_ent.items():
            ps = p[idx]
            j = idx[int(np.argmax(ps))]
            mx, mn, mean = float(ps.max()), float(ps.min()), float(ps.mean())
            elig = mx >= th["link"] and mn >= th["veto"] and mean >= th["avg"]
            out.append(EntityMatch(e, mx, mean, mn, cands[j]["record_id"], len(idx), elig))
        out.sort(key=lambda m: -m.score)
        out = out[:top]
        # explanations only for the few entries a human would look at; SHAP (pred_contrib) is the
        # expensive step, so it runs on the single best pair of each, never on the whole candidate set
        for m in out[:3]:
            if m.score >= th["review_lo"] or m.eligible:
                j = next(i for i, c in enumerate(cands) if c["record_id"] == m.best_record_id)
                tc = top_contributions(self.m.contrib(F.iloc[[j]])[0], self.m.feature_names) if explain else None
                m.reasons = pair_reasons(F.iloc[j], m.score, tc)
        return out

    # ------------------------------------------------------------------ linking
    def link(self, raw: dict | None, norm: dict | None = None, record_id: int | None = None,
             persist: bool = True, batch: str = "live", explain: bool = True) -> LinkResult:
        norm = norm or normalize_record(raw)
        th, version = self.m.thresholds, self.m.version
        record_id = record_id if record_id is not None else self.store.next_record_id()
        matches = self.match(norm, explain=explain)
        eligible = [m for m in matches if m.eligible]
        reviews = []
        if eligible:
            best = eligible[0]
            entity_id, decision, score = best.entity_id, "auto", best.score
            for other in eligible[1:]:                 # new record bridges two entities -> propose merge
                reviews.append({"a": record_id, "b": other.best_record_id, "score": other.score, "kind": "possible_duplicate_entity",
                                "reasons": ["POSSIBLE_DUPLICATE_ENTITY: record also matches entity %d" % other.entity_id] + other.reasons})
        else:
            entity_id, decision = None, "new_entity"
            score = matches[0].score if matches else 0.0
        for m in matches:
            if m.entity_id == (entity_id if eligible else None):
                continue
            if eligible and m is eligible[0]:
                continue
            if m.score >= th["review_lo"] and not m.eligible and m.score < 1.0:
                kind = "blocked_merge" if m.score >= th["link"] else "uncertain_pair"
                rs = list(m.reasons)
                if kind == "blocked_merge":
                    rs.insert(0, "CONSTRAINT_BLOCKED: strong link to one member but conflicting evidence from another member of the entity")
                reviews.append({"a": record_id, "b": m.best_record_id, "score": m.score, "kind": kind, "reasons": rs or ["MODEL_UNCERTAIN"]})
        log.info("link record=%s decision=%s entity=%s score=%.3f cands=%d reviews=%d", record_id, decision, entity_id, score, len(matches), len(reviews))
        if persist:
            if entity_id is None:
                entity_id = self.store.new_entity()
            self.store.add_record(record_id, raw or {}, norm, entity_id, score, decision, version, batch)
            for rv in reviews:
                self.store.add_review(rv["a"], rv["b"], rv["score"], rv["reasons"], rv["kind"], version)
        return LinkResult(record_id, entity_id, decision, float(score), version, matches, reviews, len(matches))
