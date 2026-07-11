"""Train RF / XGBoost / compact MLP on the hybrid 320-D dataset.

For each model:
  - Stratified 80/20 train/test split by label
  - Fit, predict on test
  - Report Overall Accuracy + Macro F1, both global and per RESOLVE biome
  - Save the trained estimator as joblib

Output:
  models/rf.joblib
  models/xgb.joblib
  models/mlp.joblib
  data/training_results.txt    -- human-readable summary
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from src.models import make_rf, make_xgb, make_mlp, drop_nan_rows  # noqa: E402
from src.evaluate import evaluate, report_summary, BIOME_NAMES  # noqa: E402
from config import DW_CLASSES  # noqa: E402

DATA = REPO_ROOT / "data"
MODELS_DIR = REPO_ROOT / "models"
MODELS_DIR.mkdir(exist_ok=True)


def main() -> None:
    print("Loading hybrid dataset ...")
    d = np.load(DATA / "hybrid_dataset.npz")
    X, y, biome = d["X"], d["y"], d["biome"]
    print(f"  X: {X.shape}  y: {y.shape}  classes: {sorted(set(y.tolist()))}")

    # Drop any residual NaN (shouldn't have any after build_hybrid_dataset)
    X, y, biome = drop_nan_rows(X, y, biome)
    print(f"  After drop_nan: X={X.shape}")

    # 80/20 stratified split by class label.
    X_tr, X_te, y_tr, y_te, b_tr, b_te = train_test_split(
        X, y, biome, test_size=0.2, random_state=42, stratify=y,
    )
    print(f"  Train: {X_tr.shape}   Test: {X_te.shape}")

    factories = {"rf": make_rf, "xgb": make_xgb, "mlp": make_mlp}

    results: dict[str, dict] = {}
    report_lines: list[str] = ["HYBRID DATASET (AlphaEarth-stack + TESSERA-2024) -- 320-D features\n"]
    report_lines.append(f"Train n={len(y_tr):,}, Test n={len(y_te):,}, "
                         f"features=320, classes=9\n\n")

    for name, factory in factories.items():
        print(f"\n=== {name.upper()} ===")
        model = factory(num_class=9) if name == "xgb" else factory()
        t0 = time.time()
        model.fit(X_tr, y_tr)
        train_t = time.time() - t0
        metrics = evaluate(model, X_te, y_te, biomes_test=b_te)
        results[name] = metrics
        print(f"  trained in {train_t:.1f}s")
        print(report_summary(metrics))

        # Persist model
        joblib.dump(model, MODELS_DIR / f"{name}.joblib")

        # Append to report
        report_lines.append(f"\n=== {name.upper()} (trained {train_t:.1f}s) ===\n")
        report_lines.append(report_summary(metrics))
        report_lines.append("\n")
        report_lines.append("Classification report:\n")
        report_lines.append(metrics["classification_report"])
        report_lines.append("\n")

    # Side-by-side comparison
    print("\n\n=== SUMMARY ===")
    print(f"{'model':<6}  {'OA':>7}  {'Macro F1':>10}")
    summary_table = [f"\n=== SUMMARY ===\n{'model':<6}  {'OA':>7}  {'Macro F1':>10}\n"]
    for name, m in results.items():
        line = f"{name:<6}  {m['overall_accuracy']:.4f}   {m['macro_f1']:.4f}"
        print(line)
        summary_table.append(line + "\n")

    # Save full text report
    out_txt = DATA / "training_results.txt"
    out_txt.write_text("".join(report_lines + summary_table), encoding="utf-8")
    print(f"\nWrote {out_txt}")

    # Save metrics JSON for later use
    json_safe = {}
    for name, m in results.items():
        json_safe[name] = {
            "overall_accuracy": m["overall_accuracy"],
            "macro_f1": m["macro_f1"],
            "per_biome": m.get("per_biome", {}),
        }
    (DATA / "training_results.json").write_text(json.dumps(json_safe, indent=2),
                                                  encoding="utf-8")
    print(f"Wrote {DATA / 'training_results.json'}")


if __name__ == "__main__":
    main()
