"""Pairwise matcher: LightGBM on similarity features. Artifact = model + the train-set
statistics needed at inference (name rarity) + thresholds + version string."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd

from .features import NameStats

MODEL_VERSION_PREFIX = "gbm"


@dataclass
class Matcher:
    booster: lgb.Booster
    feature_names: list
    stats: NameStats
    thresholds: dict = field(default_factory=lambda: {"link": 0.5, "review_lo": 0.2, "veto": 0.03, "avg": 0.5})
    version: str = "gbm-untrained"
    meta: dict = field(default_factory=dict)

    def predict(self, F: pd.DataFrame) -> np.ndarray:
        return self.booster.predict(F[self.feature_names], num_threads=8 if len(F) > 20000 else 1)

    def contrib(self, F: pd.DataFrame) -> np.ndarray:
        """Per-feature SHAP-style contributions in log-odds (last column = bias)."""
        return self.booster.predict(F[self.feature_names], pred_contrib=True, num_threads=8 if len(F) > 20000 else 1)

    def save(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)

    @staticmethod
    def load(path: str | Path) -> "Matcher":
        return joblib.load(path)


def train_matcher(Xtr: pd.DataFrame, ytr: np.ndarray, Xva: pd.DataFrame, yva: np.ndarray, stats: NameStats,
                  seed: int = 7, n_estimators: int = 1500) -> Matcher:
    params = dict(objective="binary", learning_rate=0.04, num_leaves=63, min_child_samples=40,
                  feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=2.0,
                  seed=seed, verbose=-1, num_threads=8, metric="binary_logloss")
    dtr = lgb.Dataset(Xtr, ytr.astype(int))
    dva = lgb.Dataset(Xva, yva.astype(int), reference=dtr)
    booster = lgb.train(params, dtr, num_boost_round=n_estimators, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(50, verbose=False)])
    tag = hashlib.sha1(booster.model_to_string().encode()).hexdigest()[:8]
    return Matcher(booster=booster, feature_names=list(Xtr.columns), stats=stats,
                   version=f"{MODEL_VERSION_PREFIX}-{tag}", meta={"best_iteration": booster.best_iteration, "params": params})
