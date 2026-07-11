"""Save test-set predictions + coords for the Streamlit demo.

Loads the hybrid dataset, recreates the same 80/20 stratified split that
`scripts/train.py` used, runs the trained XGBoost on the test set, and saves
everything needed for the visualisation app.

Output: data/test_predictions.npz
    lon, lat    (n,)           -- coordinates of test points
    y_true      (n,)  int      -- true label
    y_pred      (n,)  int      -- XGBoost predicted label
    biome       (n,)  float    -- biome id
    correct     (n,)  bool     -- y_true == y_pred
    proba       (n, 9) float   -- XGBoost class probabilities
"""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA = REPO_ROOT / "data"
MODELS = REPO_ROOT / "models"

d = np.load(DATA / "hybrid_dataset.npz")
X = d["X"]; y = d["y"]; biome = d["biome"]; lon = d["lon"]; lat = d["lat"]

# Same split as train.py (same random_state, same stratification key)
X_tr, X_te, y_tr, y_te, b_tr, b_te, lo_tr, lo_te, la_tr, la_te = train_test_split(
    X, y, biome, lon, lat, test_size=0.2, random_state=42, stratify=y,
)
print(f"Test set: {len(X_te):,} points")

model = joblib.load(MODELS / "xgb.joblib")
y_pred = model.predict(X_te)
proba = model.predict_proba(X_te)
correct = (y_pred == y_te)
print(f"Test OA: {correct.mean():.4f}")

out = DATA / "test_predictions.npz"
np.savez_compressed(
    out,
    lon=lo_te, lat=la_te,
    y_true=y_te.astype(np.int8),
    y_pred=y_pred.astype(np.int8),
    biome=b_te,
    correct=correct,
    proba=proba.astype(np.float32),
)
print(f"Wrote {out}  ({out.stat().st_size/1e6:.2f} MB)")
