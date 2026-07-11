"""Train RF / XGBoost / compact MLP on the enriched 401-D dataset.

Differences vs scripts/train.py:
  - Loads data/hybrid_dataset_enriched.npz (401-D)
  - XGBoost trained with class-balanced sample weights
  - RF already uses class_weight='balanced_subsample' (in src/models.py)
  - Outputs models/{rf,xgb,mlp}_enriched.joblib + data/training_results_enriched.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_sample_weight

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.models import make_rf, make_xgb, make_mlp, drop_nan_rows  # noqa: E402
from src.evaluate import evaluate, report_summary  # noqa: E402

DATA = ROOT / "data"
MODELS = ROOT / "models"

d = np.load(DATA / "hybrid_dataset_enriched.npz")
X, y, biome = d["X"], d["y"], d["biome"]
X, y, biome = drop_nan_rows(X, y, biome)
print(f"Enriched dataset: X={X.shape}  y={y.shape}")

X_tr, X_te, y_tr, y_te, b_tr, b_te = train_test_split(
    X, y, biome, test_size=0.2, random_state=42, stratify=y,
)
print(f"Train {X_tr.shape}  Test {X_te.shape}")

sample_w = compute_sample_weight("balanced", y_tr)
print(f"Class-balanced sample weights (mean={sample_w.mean():.3f}, "
       f"min={sample_w.min():.3f}, max={sample_w.max():.3f})")

results: dict[str, dict] = {}
for name, factory in [("rf", make_rf), ("xgb", make_xgb), ("mlp", make_mlp)]:
    print(f"\n=== {name.upper()} ===")
    model = factory(num_class=9) if name == "xgb" else factory()
    t0 = time.time()
    if name == "xgb":
        model.fit(X_tr, y_tr, sample_weight=sample_w)
    else:
        # RF already uses class_weight='balanced_subsample'; MLP doesn't accept
        # sample_weight, so we leave it unchanged.
        model.fit(X_tr, y_tr)
    elapsed = time.time() - t0
    metrics = evaluate(model, X_te, y_te, biomes_test=b_te)
    results[name] = metrics
    print(f"  trained in {elapsed:.1f}s")
    print(report_summary(metrics))
    joblib.dump(model, MODELS / f"{name}_enriched.joblib")

# Save JSON for the figure pipeline
json_safe = {
    name: {
        "overall_accuracy": m["overall_accuracy"],
        "macro_f1": m["macro_f1"],
        "per_biome": m.get("per_biome", {}),
    } for name, m in results.items()
}
(DATA / "training_results_enriched.json").write_text(
    json.dumps(json_safe, indent=2), encoding="utf-8"
)
print(f"\nWrote {DATA / 'training_results_enriched.json'}")

# Comparison table
print("\n=== BASELINE (320-D) vs ENRICHED (401-D + class weights) ===")
with open(DATA / "training_results.json", encoding="utf-8") as f:
    baseline = json.load(f)
print(f"{'model':<6}  {'OA base':>8}  {'OA new':>8}  {'dOA':>8}  "
       f"{'F1 base':>8}  {'F1 new':>8}  {'dF1':>8}")
for n in ("rf", "xgb", "mlp"):
    b_oa = baseline[n]["overall_accuracy"]; b_f1 = baseline[n]["macro_f1"]
    e_oa = results[n]["overall_accuracy"]; e_f1 = results[n]["macro_f1"]
    print(f"{n:<6}  {b_oa:>8.4f}  {e_oa:>8.4f}  {e_oa - b_oa:>+8.4f}  "
           f"{b_f1:>8.4f}  {e_f1:>8.4f}  {e_f1 - b_f1:>+8.4f}")
