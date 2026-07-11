"""Evaluation harness — Overall Accuracy + Macro F1, globally and per biome.

Per the Case #7 spec: the trained classifier "must perform equally well
across diverse, globally distributed biomes" and evaluation should focus on
OA and Macro F1 calculated across stratified eco-regions.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

# RESOLVE 2017 biome IDs -> readable name. Numeric IDs come from BIOME_NUM.
BIOME_NAMES: dict[int, str] = {
    1: "Tropical & Subtropical Moist Broadleaf Forests",
    2: "Tropical & Subtropical Dry Broadleaf Forests",
    3: "Tropical & Subtropical Coniferous Forests",
    4: "Temperate Broadleaf & Mixed Forests",
    5: "Temperate Conifer Forests",
    6: "Boreal Forests/Taiga",
    7: "Tropical & Subtropical Grasslands, Savannas & Shrublands",
    8: "Temperate Grasslands, Savannas & Shrublands",
    9: "Flooded Grasslands & Savannas",
    10: "Montane Grasslands & Shrublands",
    11: "Tundra",
    12: "Mediterranean Forests, Woodlands & Scrub",
    13: "Deserts & Xeric Shrublands",
    14: "Mangroves",
}


def evaluate(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    biomes_test: np.ndarray | None = None,
    *,
    min_biome_n: int = 10,
) -> dict:
    """Run model.predict on X_test, then compute OA/Macro F1 globally and per biome.

    Returns:
        {
            "overall_accuracy": float,
            "macro_f1": float,
            "classification_report": str,
            "confusion_matrix": np.ndarray,
            "per_biome": {biome_id: {"name": str, "n": int, "oa": float, "macro_f1": float}}
        }
    """
    pred = model.predict(X_test)
    result = {
        "overall_accuracy": float(accuracy_score(y_test, pred)),
        "macro_f1": float(f1_score(y_test, pred, average="macro", zero_division=0)),
        "classification_report": classification_report(y_test, pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, pred),
    }
    if biomes_test is not None:
        per_biome: dict[int, dict] = {}
        for b in sorted(np.unique(biomes_test[~pd.isna(biomes_test)])):
            b_int = int(b)
            mask = biomes_test == b
            n = int(mask.sum())
            if n < min_biome_n:
                continue
            per_biome[b_int] = {
                "name": BIOME_NAMES.get(b_int, f"biome_{b_int}"),
                "n": n,
                "oa": float(accuracy_score(y_test[mask], pred[mask])),
                "macro_f1": float(
                    f1_score(y_test[mask], pred[mask], average="macro", zero_division=0)
                ),
            }
        result["per_biome"] = per_biome
    return result


def report_summary(metrics: dict) -> str:
    """Render the evaluate() output as a printable string."""
    lines = [
        f"Overall accuracy: {metrics['overall_accuracy']:.4f}",
        f"Macro F1       : {metrics['macro_f1']:.4f}",
    ]
    if "per_biome" in metrics and metrics["per_biome"]:
        lines.append("\nPer-biome metrics (n >= 30):")
        lines.append(f"  {'biome':4s} {'n':>5s}  {'OA':>6s}  {'F1m':>6s}  name")
        for b, m in sorted(metrics["per_biome"].items()):
            lines.append(f"  {b:4d} {m['n']:>5d}  {m['oa']:6.4f}  {m['macro_f1']:6.4f}  {m['name']}")
    return "\n".join(lines)
