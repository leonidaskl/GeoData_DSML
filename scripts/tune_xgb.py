"""Optuna hyperparameter search for XGBoost on baseline + biome (335-D).

3-fold stratified CV on the training set; objective = Macro F1.
After search, the best model is refit on the full train set and evaluated
on the held-out test split.  Outputs:
  - data/best_xgb_params.json
  - models/xgb_tuned.joblib
  - data/training_results_tuned.json    (overwrites the XGB row only)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import optuna
import xgboost as xgb
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.evaluate import evaluate, report_summary  # noqa: E402
from src.models import drop_nan_rows  # noqa: E402

DATA = ROOT / "data"
MODELS = ROOT / "models"
N_TRIALS = 40
N_FOLDS = 3
SEED = 42


# Load baseline + biome one-hot = 335-D
base = np.load(DATA / "hybrid_dataset.npz")
en = np.load(DATA / "hybrid_dataset_enriched.npz")
biome_oh = en["X"][:, 386:401]   # 15-D biome one-hot
X = np.concatenate([base["X"], biome_oh], axis=1).astype(np.float32)
y = base["y"]; biome = base["biome"]; lon = base["lon"]; lat = base["lat"]
X, y, biome = drop_nan_rows(X, y, biome)
print(f"Tuning input: X={X.shape}  y={y.shape}")

X_tr, X_te, y_tr, y_te, b_tr, b_te = train_test_split(
    X, y, biome, test_size=0.2, random_state=SEED, stratify=y,
)
print(f"Train {X_tr.shape}  Test {X_te.shape}")


def objective(trial: optuna.Trial) -> float:
    params = {
        "n_estimators":     trial.suggest_int  ("n_estimators",     150, 700),
        "max_depth":        trial.suggest_int  ("max_depth",         3,  10),
        "learning_rate":    trial.suggest_float("learning_rate",    0.02, 0.30, log=True),
        "subsample":        trial.suggest_float("subsample",        0.60, 1.00),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.60, 1.00),
        "min_child_weight": trial.suggest_int  ("min_child_weight",   1, 12),
        "gamma":            trial.suggest_float("gamma",            0.00, 5.00),
        "reg_alpha":        trial.suggest_float("reg_alpha",        0.00, 1.00),
        "reg_lambda":       trial.suggest_float("reg_lambda",       0.00, 2.00),
    }
    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    scores = []
    for fold_tr, fold_val in skf.split(X_tr, y_tr):
        clf = xgb.XGBClassifier(
            **params,
            tree_method="hist", n_jobs=-1,
            objective="multi:softprob", num_class=9,
            random_state=SEED, verbosity=0,
        )
        clf.fit(X_tr[fold_tr], y_tr[fold_tr])
        pred = clf.predict(X_tr[fold_val])
        scores.append(f1_score(y_tr[fold_val], pred, average="macro",
                                zero_division=0))
    return float(np.mean(scores))


print(f"\nRunning Optuna: {N_TRIALS} trials × {N_FOLDS}-fold CV …")
optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="maximize", study_name="xgb_335d_macroF1",
                             sampler=optuna.samplers.TPESampler(seed=SEED))
t0 = time.time()
study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=False)
elapsed = time.time() - t0
print(f"Done in {elapsed/60:.1f} min")
print(f"Best CV Macro F1: {study.best_value:.4f}")
print(f"Best params:")
for k, v in study.best_params.items():
    print(f"  {k:20s} = {v}")

(DATA / "best_xgb_params.json").write_text(
    json.dumps(study.best_params, indent=2), encoding="utf-8"
)

# Refit on full train set with best params, evaluate on held-out test set
print("\nRefitting on full train set with best params …")
best = xgb.XGBClassifier(
    **study.best_params,
    tree_method="hist", n_jobs=-1,
    objective="multi:softprob", num_class=9,
    random_state=SEED, verbosity=0,
)
best.fit(X_tr, y_tr)
metrics = evaluate(best, X_te, y_te, biomes_test=b_te)
print(report_summary(metrics))

joblib.dump(best, MODELS / "xgb_tuned.joblib")

# Compare to old baseline + new tuned
print("\n=== XGBoost — feature & tuning progression on test set ===")
with open(DATA / "training_results.json", encoding="utf-8") as f:
    baseline = json.load(f)
print(f"{'model':<40s}  {'OA':>7s}  {'F1m':>7s}")
print(f"{'baseline 320-D XGBoost (defaults)':<40s}  {baseline['xgb']['overall_accuracy']:>7.4f}  {baseline['xgb']['macro_f1']:>7.4f}")
print(f"{'baseline+biome 335-D, tuned XGBoost':<40s}  {metrics['overall_accuracy']:>7.4f}  {metrics['macro_f1']:>7.4f}")
print(f"{'delta':<40s}  {metrics['overall_accuracy'] - baseline['xgb']['overall_accuracy']:>+7.4f}  {metrics['macro_f1'] - baseline['xgb']['macro_f1']:>+7.4f}")

# Save a tuned variant of the metrics JSON (only xgb row changes)
out = json.loads((DATA / "training_results.json").read_text(encoding="utf-8"))
out["xgb_tuned"] = {
    "overall_accuracy": metrics["overall_accuracy"],
    "macro_f1": metrics["macro_f1"],
    "per_biome": metrics.get("per_biome", {}),
    "params": study.best_params,
    "cv_macro_f1": study.best_value,
    "n_trials": N_TRIALS,
}
(DATA / "training_results_tuned.json").write_text(
    json.dumps(out, indent=2), encoding="utf-8"
)
print(f"\nWrote {DATA / 'training_results_tuned.json'}")
