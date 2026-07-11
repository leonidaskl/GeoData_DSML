# Planetary Land Cover via Hybrid AlphaEarth + TESSERA Embeddings

Master's project for **«Ανάλυση και Επεξεργασία Γεωχωρικών Δεδομένων»** (Management &
Processing of Big Earth Observation Data), MSc in Data Science and Machine Learning.
Based on Example Case #7 (Planetary-Scale Mapping via Foundation Embeddings), with the
professor's suggested pivot toward **TESSERA** and **multi-year embeddings**.

## Idea in one sentence

Train a lightweight classifier on a **hybrid 320-D feature vector** — AlphaEarth annual
embeddings for 2017/2020/2024 (temporal context, 192-D) concatenated with the multi-modal
TESSERA-2024 embedding (current state, 128-D) — paired with **Dynamic World** land-cover
labels, then deliver an interactive Streamlit web app where the user places a polygon and
gets a thematic land-cover map.

## Why hybrid (the key empirical finding)

We first tried a pure multi-year TESSERA stack, but empirical probing (45 globally-stratified
points × 7 years) showed TESSERA's **backward extension is incomplete**: ~17% valid coverage
for 2018–2023 vs ~91% for 2024. So we use AlphaEarth (fully covered 2017–2024) for the
temporal axis and keep TESSERA for the rich 2024 current-state vector. See
[report/journal.md](report/journal.md) for the full story.

## Datasets

| Role | Dataset | Access |
|------|---------|--------|
| Features (current state) | TESSERA 2024 (128-D, S1 SAR + S2) | `geotessera` library; tiles cached locally |
| Features (temporal context) | AlphaEarth Annual 2017/2020/2024 (64-D each) | Google Earth Engine, `GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL` |
| Labels | Dynamic World v1 (9 classes) | Google Earth Engine, `GOOGLE/DYNAMICWORLD/V1` |
| Eco-region stratification | RESOLVE Ecoregions 2017 | Google Earth Engine, `RESOLVE/ECOREGIONS/2017` |

## Results (test set)

| Model | OA | Macro F1 |
|-------|----|----------|
| Random Forest | 0.740 | 0.746 |
| **XGBoost (best)** | **0.768** | **0.776** |
| Compact MLP | 0.757 | 0.768 |

Best reported configuration: baseline 320-D + biome one-hot = 335-D → OA 0.769, Macro F1 0.780.

## Pipeline

1. **Ground-truth sampling (EE)** — globally stratified points, Dynamic World annual
   `qualityMosaic` (JJA 2024). `scripts/sample_global.py`.
2. **Biome attachment (local)** — RESOLVE BIOME_NUM per point. `scripts/add_biome.py`.
3. **Feature extraction** —
   - AlphaEarth 2017/2020/2024 via EE (`scripts/fetch_alphaearth.py` + `merge_alphaearth.py`).
   - TESSERA 2024 via geotessera, 30×30 px (300 m) patch-mean (`scripts/fetch_tessera_2024.py`).
   - Concatenate → 320-D (`scripts/build_hybrid_dataset.py`).
4. **Training + evaluation** — RF / XGBoost / MLP; OA + Macro F1 globally and per biome
   (`scripts/train.py`, `src/evaluate.py`).
5. **Delivery** — Streamlit app: place a polygon → thematic land-cover map (`streamlit/app.py`).

## Setup

```powershell
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
Copy-Item .env.example .env       # then set EE_PROJECT to your GCP project ID
python src\ee_init.py             # one-time Earth Engine auth
```

### TESSERA tile cache

TESSERA tiles are downloaded locally (~700 GB for the full training set). The cache path is
pinned in `src/tessera_features.py::DEFAULT_EMBEDDINGS_DIR` (currently `D:/geotessera_cache`).
Change it to a drive with enough free space. The live app only needs tiles for the areas you
classify, downloaded on demand.

## Run the app

```powershell
streamlit run streamlit\app.py
```

Then open <http://localhost:8501>. Click on the satellite map to place a hexagonal AOI,
adjust the radius/grid on the sidebar, and press **Classify this AOI**. The live app uses the
offline TESSERA-2024-only model (`models/xgb_tessera_only.joblib`) so it needs no Earth Engine
calls — only geotessera tile downloads.

## Project layout

```
src/                       # Python package
  ee_init.py               # Earth Engine authentication
  sampling.py              # EE-side labels-only stratified sampling
  tessera_features.py      # parallel TESSERA feature extraction with patch-mean
  models.py                # RF / XGBoost / MLP factories
  evaluate.py              # OA + Macro F1, global and per RESOLVE biome
  inference.py             # apply a trained classifier to a user-drawn polygon
scripts/                   # runnable scripts (sampling, feature fetch, training, ablation, tuning)
streamlit/app.py           # the interactive delivery app
notebooks/report_figures.ipynb  # regenerates report figures 1–6 from data/
config.py                  # central constants
report/
  report.tex               # the Greek report (compile with pdfLaTeX + babel-greek)
  figures/                 # report figures (01–06 generated; demo_*.png are app screenshots)
  journal.md               # running English methodology log (basis for the report)
```

Not committed (see `.gitignore`): `.venv/`, `data/` (~47 MB), most of `models/` (large RF
models), the TESSERA tile cache, and LaTeX build artifacts. Only the small deployment model
`models/xgb_tessera_only.joblib` is kept so the app can run.

## Reproducing the report figures

`data/` is gitignored, so the pre-generated figures in `report/figures/` (01–06) are committed.
To regenerate them you must first rebuild the datasets with the scripts above, then run
`notebooks/report_figures.ipynb`.
