"""Train a TESSERA-2024-only model for the offline-capable Streamlit app.

The hybrid 320-D model is the headline result (in the report). This script
trains a parallel model using ONLY the TESSERA-2024 128-D block, which the
deployed app can use without any Earth Engine calls.

Output:
  models/xgb_tessera_only.joblib
  data/tessera_only_results.json
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.models import make_rf, make_xgb, make_mlp  # noqa: E402
from src.evaluate import evaluate, report_summary  # noqa: E402

DATA = REPO_ROOT / "data"
MODELS = REPO_ROOT / "models"

# Load the hybrid dataset and slice out only the TESSERA block (columns 192-319)
d = np.load(DATA / "hybrid_dataset.npz")
X_full = d["X"]
X = X_full[:, 192:]  # the last 128 dims are TESSERA-2024
y = d["y"]; biome = d["biome"]
print(f"TESSERA-only X: {X.shape}  (vs hybrid: {X_full.shape})")

X_tr, X_te, y_tr, y_te, b_tr, b_te = train_test_split(
    X, y, biome, test_size=0.2, random_state=42, stratify=y,
)
print(f"Train {X_tr.shape}  Test {X_te.shape}")

factories = {"rf": make_rf, "xgb": make_xgb, "mlp": make_mlp}
results = {}
for name, factory in factories.items():
    model = factory(num_class=9) if name == "xgb" else factory()
    t0 = time.time()
    model.fit(X_tr, y_tr)
    metrics = evaluate(model, X_te, y_te, biomes_test=b_te)
    results[name] = metrics
    print(f"\n=== {name.upper()} (trained {time.time()-t0:.1f}s) ===")
    print(report_summary(metrics))
    joblib.dump(model, MODELS / f"{name}_tessera_only.joblib")

# Comparison table
print("\n\n=== TESSERA-ONLY vs HYBRID (overall, test set) ===")
hybrid_json = json.loads((DATA / "training_results.json").read_text(encoding="utf-8"))
print(f"{'model':<6}  {'TESSERA only':>15}  {'Hybrid 320-D':>15}  {'delta':>8}")
for name in factories:
    t_oa = results[name]["overall_accuracy"]; t_f1 = results[name]["macro_f1"]
    h_oa = hybrid_json[name]["overall_accuracy"]; h_f1 = hybrid_json[name]["macro_f1"]
    print(f"{name:<6}  OA {t_oa:.4f} F1m {t_f1:.4f}  OA {h_oa:.4f} F1m {h_f1:.4f}  "
          f"OA {t_oa-h_oa:+.4f} F1m {t_f1-h_f1:+.4f}")

# Save JSON for the app
json_safe = {}
for name, m in results.items():
    json_safe[name] = {
        "overall_accuracy": m["overall_accuracy"],
        "macro_f1": m["macro_f1"],
        "per_biome": m.get("per_biome", {}),
    }
(DATA / "tessera_only_results.json").write_text(
    json.dumps(json_safe, indent=2), encoding="utf-8"
)
print(f"\nWrote {DATA / 'tessera_only_results.json'}")
