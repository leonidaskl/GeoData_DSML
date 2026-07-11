"""Model factories.

Three lightweight classifiers per the Case #7 spec: Random Forest, XGBoost,
and a compact MLP. Each factory returns a fit-able estimator with the SAME
interface (`.fit(X, y)`, `.predict(X)`, `.predict_proba(X)`), so the training
+ evaluation harness is model-agnostic.

The MLP is wrapped in a `StandardScaler` because TESSERA embeddings are NOT
L2-normalized (range roughly [-9, +13]); without scaling the network struggles
to converge. RF and XGBoost are scale-invariant and don't need it.
"""
from __future__ import annotations

import numpy as np
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

DEFAULT_SEED = 42


def make_rf(random_state: int = DEFAULT_SEED) -> RandomForestClassifier:
    """Random Forest with class-balanced bootstrap samples."""
    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=random_state,
        class_weight="balanced_subsample",
    )


def make_xgb(num_class: int = 9, random_state: int = DEFAULT_SEED) -> xgb.XGBClassifier:
    """XGBoost classifier with histogram tree method (fast on CPU)."""
    return xgb.XGBClassifier(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.9,
        colsample_bytree=0.9,
        tree_method="hist",
        n_jobs=-1,
        random_state=random_state,
        objective="multi:softprob",
        num_class=num_class,
        eval_metric="mlogloss",
    )


def make_mlp(
    hidden: tuple[int, ...] = (256, 128),
    random_state: int = DEFAULT_SEED,
) -> Pipeline:
    """Compact MLP wrapped in a StandardScaler (important for TESSERA)."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=hidden,
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=256,
            learning_rate_init=1e-3,
            max_iter=200,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=15,
            random_state=random_state,
        )),
    ])


MODELS: dict[str, callable] = {
    "rf": make_rf,
    "xgb": make_xgb,
    "mlp": make_mlp,
}


def drop_nan_rows(X: np.ndarray, y: np.ndarray, *extras: np.ndarray) -> tuple[np.ndarray, ...]:
    """Drop rows where any column of X is NaN.

    TESSERA returns NaN for points whose tile doesn't exist (ocean-only cells).
    The Track A AlphaEarth path can also leave NaN if a point fell outside the
    AlphaEarth footprint (rare, polar). Use this before training.
    """
    mask = ~np.isnan(X).any(axis=1)
    return (X[mask], y[mask], *(e[mask] for e in extras))
