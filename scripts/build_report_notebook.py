"""Build `notebooks/report_figures.ipynb` programmatically with `nbformat`.

Why: writing .ipynb JSON by hand is fragile (escaping pain). This script
defines each cell as a Python string and lets nbformat handle the encoding.

Run:  python scripts/build_report_notebook.py
"""
from __future__ import annotations

from pathlib import Path

import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT = REPO_ROOT / "notebooks" / "report_figures.ipynb"
OUT.parent.mkdir(exist_ok=True)

nb = nbf.v4.new_notebook()


def md(text: str) -> None:
    nb.cells.append(nbf.v4.new_markdown_cell(text))


def code(text: str) -> None:
    nb.cells.append(nbf.v4.new_code_cell(text))


# ============================================================
# Title + setup
# ============================================================
md("""# Report figures (1–6)

Generates the figures used in the LaTeX report.  Outputs go to
`report/figures/` as **PDF** (vector, ready for `\\includegraphics{}`) and
**PNG** (for browsing). Run all cells top-to-bottom; each figure is also
displayed inline.
""")

code("""from __future__ import annotations
import json, sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Find the project root whether we run from notebooks/ or the repo root
cwd = Path.cwd()
REPO_ROOT = cwd.parent if cwd.name == "notebooks" else cwd
DATA = REPO_ROOT / "data"
FIG_DIR = REPO_ROOT / "report" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(REPO_ROOT))
from config import DW_CLASSES, DW_PALETTE
from src.evaluate import BIOME_NAMES

# Visual defaults
plt.rcParams.update({
    "figure.dpi": 100,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
    "font.size": 11,
})
sns.set_style("whitegrid")

DW_COLORS = ["#" + c for c in DW_PALETTE]
CLASS_NAMES = [DW_CLASSES[i] for i in sorted(DW_CLASSES.keys())]

def save_fig(fig, name: str):
    pdf = FIG_DIR / f"{name}.pdf"
    png = FIG_DIR / f"{name}.png"
    fig.savefig(pdf)
    fig.savefig(png, dpi=200)
    print(f"  saved {pdf.name} + {png.name}")

print(f"Project root: {REPO_ROOT}")
print(f"Figures dir : {FIG_DIR}")
""")

# ============================================================
# Figure 1: Geographic distribution
# ============================================================
md("""## Figure 1 — Geographic distribution of the 9 000 training samples

Scatter of every globally-stratified Dynamic World sample on a world map,
coloured by the 9 DW classes. Demonstrates the planetary coverage of the
ground-truth set used for training.
""")

code("""df = pd.read_csv(DATA / "labels_2024_n1000_s300_with_biome.csv")
print(f"Loaded {len(df):,} samples")

fig, ax = plt.subplots(figsize=(13, 6.5))

# Optional country outline -- falls back gracefully if geopandas unavailable
try:
    import geopandas as gpd
    try:
        world = gpd.read_file(gpd.datasets.get_path("naturalearth_lowres"))
    except Exception:
        # geopandas >= 1.0 dropped bundled datasets
        world = gpd.read_file(
            "https://naciscdn.org/naturalearth/110m/cultural/ne_110m_admin_0_countries.zip"
        )
    world.plot(ax=ax, color="#f3f3f3", edgecolor="#bbbbbb", linewidth=0.4)
except Exception as e:
    print(f"  (no basemap: {e})")

for cls in sorted(DW_CLASSES.keys()):
    m = df["label"] == cls
    ax.scatter(df.loc[m, "lon"], df.loc[m, "lat"],
               c=DW_COLORS[cls], s=4, alpha=0.55, edgecolors="none",
               label=f"{cls} — {DW_CLASSES[cls]}")

ax.set_xlim(-180, 180); ax.set_ylim(-60, 82)
ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)")
ax.set_title(f"Geographic distribution of the {len(df):,} globally-stratified training samples\\n(Dynamic World v1, JJA 2024, qualityMosaic)")
leg = ax.legend(loc="lower left", fontsize=8, markerscale=2.5,
                framealpha=0.95, ncol=2, title="DW class")
ax.set_aspect("equal")
plt.tight_layout()
save_fig(fig, "01_geographic_distribution")
plt.show()
""")

# ============================================================
# Figure 2: Class × biome heatmap
# ============================================================
md("""## Figure 2 — Class × biome distribution of the training set

Heatmap showing how the 9 000 labelled samples are distributed across the 9
Dynamic World classes and the 14 RESOLVE biomes. Reveals which biome-class
combinations are abundant and which are sparse (relevant for the per-biome
evaluation).
""")

code("""df = pd.read_csv(DATA / "labels_2024_n1000_s300_with_biome.csv")
df["biome_name"] = df["biome"].map(
    lambda b: BIOME_NAMES.get(int(b), "Unknown") if pd.notna(b) else "No biome"
)
df["class_name"] = df["label"].map(DW_CLASSES)

cross = pd.crosstab(df["biome_name"], df["class_name"])
# keep DW class order
cross = cross[[c for c in CLASS_NAMES if c in cross.columns]]
# put No-biome row last
if "No biome" in cross.index:
    cross = cross.reindex([i for i in cross.index if i != "No biome"] + ["No biome"])

fig, ax = plt.subplots(figsize=(12, 7))
sns.heatmap(cross, annot=True, fmt="d", cmap="YlGnBu",
            cbar_kws={"label": "Number of samples"}, ax=ax,
            linewidths=0.4, linecolor="#fafafa")
ax.set_xlabel("Dynamic World class")
ax.set_ylabel("RESOLVE biome")
ax.set_title("Sample distribution: 9 000 training points across biomes × classes")
plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
save_fig(fig, "02_class_biome_heatmap")
plt.show()
""")

# ============================================================
# Figure 3: TESSERA backfill diagnostic
# ============================================================
md("""## Figure 3 — TESSERA backward-extension coverage by year

Critical empirical finding that drove the **hybrid pivot**. Probing 45
globally-stratified points across years 2018–2024 we found that TESSERA
embeddings are essentially complete only for **2024**; the published
"backward extension" covers ~17 % of globally-stratified points for prior
years. This motivates pairing TESSERA-2024 with the (fully covered)
AlphaEarth historical stack.
""")

code("""# Probe results from scripts/diagnose_years.py (n=45 per year)
years     = [2018, 2019, 2020, 2021, 2022, 2023, 2024]
valid_pct = [17.8, 17.8, 15.6, 17.8, 17.8, 17.8, 91.1]

fig, ax = plt.subplots(figsize=(8.5, 5))
colors = ["#bdbdbd" if y != 2024 else "#1565c0" for y in years]
bars = ax.bar(years, valid_pct, color=colors, edgecolor="black", linewidth=0.4)
for bar, pct in zip(bars, valid_pct):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1.6,
            f"{pct:.1f}%", ha="center", fontsize=10, fontweight="bold")
ax.set_ylim(0, 105)
ax.set_xlabel("Year")
ax.set_ylabel("Valid features (%) on 45 globally-stratified probe points")
ax.set_title("TESSERA backward-extension coverage by year\\nOnly 2024 is production-ready globally")
ax.axhline(50, ls="--", color="gray", alpha=0.5, linewidth=1)
ax.set_xticks(years)
ax.grid(axis="y", alpha=0.3)
plt.tight_layout()
save_fig(fig, "03_tessera_backfill_coverage")
plt.show()
""")

# ============================================================
# Figure 4: Hybrid vs TESSERA-only
# ============================================================
md("""## Figure 4 — Hybrid 320-D vs TESSERA-only 128-D classifier comparison

Three lightweight classifiers (Random Forest, XGBoost, compact MLP) compared
on two feature representations: the hybrid AlphaEarth + TESSERA stack
(headline 320-D used in the report) and the deployment-only TESSERA-2024
(128-D, drives the live Streamlit app). The hybrid wins consistently by
~1.5–3 points OA / 1.5–3 points Macro F1.
""")

code("""with open(DATA / "training_results.json", encoding="utf-8") as f:
    hybrid = json.load(f)
with open(DATA / "tessera_only_results.json", encoding="utf-8") as f:
    te_only = json.load(f)

models  = ["rf", "xgb", "mlp"]
m_keys  = ["overall_accuracy", "macro_f1"]
m_lab   = ["Overall Accuracy", "Macro F1"]

fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
x = np.arange(len(models)); width = 0.36

for ax, key, lab in zip(axes, m_keys, m_lab):
    h = [hybrid[m][key]  for m in models]
    t = [te_only[m][key] for m in models]
    b1 = ax.bar(x - width/2, h, width, label="Hybrid (320-D)",
                color="#1565c0", edgecolor="black", linewidth=0.4)
    b2 = ax.bar(x + width/2, t, width, label="TESSERA-only (128-D)",
                color="#ef6c00", edgecolor="black", linewidth=0.4)
    for bar, v in list(zip(b1, h)) + list(zip(b2, t)):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.008,
                f"{v:.3f}", ha="center", fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in models])
    ax.set_ylim(0, 1.0)
    ax.set_ylabel(lab)
    ax.set_title(lab)
    ax.legend(loc="lower right")
    ax.grid(axis="y", alpha=0.3)

fig.suptitle("Test-set performance: hybrid vs TESSERA-only representation",
             fontsize=13, y=1.02)
plt.tight_layout()
save_fig(fig, "04_hybrid_vs_tessera_only")
plt.show()
""")

# ============================================================
# Figure 5: Per-biome metrics heatmap
# ============================================================
md("""## Figure 5 — Per-biome OA and Macro F1 for XGBoost (320-D hybrid)

Stratified evaluation across RESOLVE biomes. Mediterranean, Desert and
Boreal biomes are the easiest; Tropical/Temperate grasslands are the
hardest (confusion among crops, grass and shrub_and_scrub).
""")

code("""with open(DATA / "training_results.json", encoding="utf-8") as f:
    hybrid = json.load(f)
per_b = hybrid["xgb"]["per_biome"]

ROBUST_N = 30
rows = []
for biome_id, b in per_b.items():
    rows.append({"biome_id": int(biome_id), "name": b["name"], "n": b["n"],
                 "OA": b["oa"], "Macro F1": b["macro_f1"]})
pb = pd.DataFrame(rows)
# Reliability tier: 0 = indicative (n<30, drawn at the top), 1 = robust (n>=30)
pb["tier"] = (pb["n"] >= ROBUST_N).astype(int)
pb = pb.sort_values(["tier", "OA"], ascending=[True, True]).reset_index(drop=True)
n_indicative = int((pb["tier"] == 0).sum())

fig, ax = plt.subplots(figsize=(10, 7))
mat = pb[["OA", "Macro F1"]].values
im = ax.imshow(mat, aspect="auto", cmap="viridis", vmin=0.30, vmax=1.00)
ax.set_xticks([0, 1])
ax.set_xticklabels(["OA", "Macro F1"], fontsize=11)
ax.set_yticks(range(len(pb)))
labels = []
for name, n, tier in zip(pb["name"], pb["n"], pb["tier"]):
    star = "* " if tier == 0 else ""
    labels.append(f"{star}{name}  (n={n})")
ax.set_yticklabels(labels, fontsize=9)
for i in range(len(pb)):
    for j in range(2):
        v = mat[i, j]
        ax.text(j, i, f"{v:.3f}", ha="center", va="center",
                color="white" if v < 0.62 else "black", fontsize=10)

# Horizontal separator between indicative (top) and robust (bottom) tiers
if n_indicative > 0 and n_indicative < len(pb):
    ax.axhline(n_indicative - 0.5, color="red", linewidth=2.0, linestyle="--")
    ax.text(2.05, n_indicative - 0.6, "indicative\\n(n<30)", color="red",
            fontsize=9, va="bottom", ha="left")
    ax.text(2.05, n_indicative - 0.4, "robust\\n(n>=30)", color="black",
            fontsize=9, va="top", ha="left")

plt.colorbar(im, ax=ax, label="Score", shrink=0.85, pad=0.12)
ax.set_title("Per-biome performance - XGBoost on 320-D hybrid features\\n(test set; * = small sample, indicative only)")
plt.tight_layout()
save_fig(fig, "05_per_biome_metrics")
plt.show()
""")

# ============================================================
# Figure 6: Confusion matrix
# ============================================================
md("""## Figure 6 — Row-normalised confusion matrix (XGBoost 320-D, test set)

Diagonal = correct. Off-diagonal cells reveal which class pairs the model
confuses (e.g. crops ↔ grass, shrub ↔ grass, snow ↔ bare in mixed alpine
pixels). This is the figure referenced in the *Discussion* section.
""")

code("""from sklearn.metrics import confusion_matrix

d = np.load(DATA / "test_predictions.npz")
y_true = d["y_true"]; y_pred = d["y_pred"]
print(f"Test set: {len(y_true):,} points  ·  OA = {(y_true == y_pred).mean():.4f}")

labels_keys = sorted(DW_CLASSES.keys())
cm = confusion_matrix(y_true, y_pred, labels=labels_keys)
cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)

fig, ax = plt.subplots(figsize=(9.5, 7.5))
sns.heatmap(cm_norm, annot=True, fmt=".2f", cmap="Blues",
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            cbar_kws={"label": "Row-normalised proportion"},
            annot_kws={"size": 9}, ax=ax, linewidths=0.3, linecolor="#fafafa")
ax.set_xlabel("Predicted class")
ax.set_ylabel("True class")
ax.set_title("XGBoost (320-D hybrid) — confusion matrix on the test set\\n(each row sums to 1)")
plt.xticks(rotation=35, ha="right")
plt.yticks(rotation=0)
plt.tight_layout()
save_fig(fig, "06_confusion_matrix")
plt.show()
""")

# ============================================================
# Wrap-up
# ============================================================
md("""---
All six figures saved to `report/figures/` as PDF (LaTeX vector) and PNG
(preview).  Include in LaTeX with e.g.:

```latex
\\begin{figure}[t]
  \\centering
  \\includegraphics[width=.95\\linewidth]{figures/04_hybrid_vs_tessera_only.pdf}
  \\caption{Hybrid 320-D vs TESSERA-only 128-D test-set performance.}
  \\label{fig:hybrid-vs-tessera}
\\end{figure}
```
""")


# ============================================================
# Write notebook
# ============================================================
with open(OUT, "w", encoding="utf-8") as f:
    nbf.write(nb, f)
print(f"Wrote {OUT.relative_to(REPO_ROOT)} ({len(nb.cells)} cells)")
