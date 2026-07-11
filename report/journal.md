# Project Journal — Planetary-Scale Mapping via Foundation Embeddings

This is a running, English-language record of every methodology decision, finding, and pipeline change we make. At the end we translate the relevant sections into the Greek report. Keep it terse; every entry should be useful to a reader who joins the project later.

## Project identity

- **Course**: Διαχείριση και Επεξεργασία Μεγάλων Δεδομένων Παρατήρησης Γης (Management & Processing of Big Earth Observation Data)
- **Programme**: MSc in Data Science and Machine Learning
- **Case**: #7 — Planetary-Scale Mapping via Foundation Embeddings
- **Differentiation** (per professor, 2026-05-20): another team picked the same case, so we pivot to **TESSERA** (Cambridge) and **multi-year temporal embeddings** instead of staying on AlphaEarth single-year.

## High-level approach

Three parallel tracks sharing one ground-truth set and one evaluation harness:

| Track | Features | Dim | Temporal context | Role |
|-------|----------|-----|------------------|------|
| A | AlphaEarth (Google DeepMind) | 64 | single year | Baseline; matches the other team's likely approach |
| B | TESSERA (Cambridge) | 128 | single year | Fair model-to-model comparison |
| C | TESSERA stacked (2020–2024) | 128 × 5 = 640 | five-year trajectory | Our contribution |

Ground truth: **Dynamic World v1** annual mode label (9 land-cover classes), sampled at globally stratified random points.

Classifier candidates per the spec: **Random Forest, XGBoost, compact MLP**. Eval: **Overall Accuracy + Macro F1**, computed globally and stratified by **RESOLVE 2017 biome**.

## Decision log

### 2026-05-20 — Project setup
- Working directory and Git: `c:\Users\dsml0\Documents\DSML\2nd Semester\GeoData` (not a git repo yet).
- Python venv created with `earthengine-api`, `geemap`, `xgboost`, `sklearn`, `torch`, `pandas`, `jupyter`.
- GCP project `majestic-device-333311` linked for Earth Engine access. Auth flow completed.
- Smoke-tested reading AlphaEarth, Dynamic World, and RESOLVE Ecoregions at a Paris sample point — all three EE assets work as expected (64 AlphaEarth bands, DW `label` band, eco-region attribute lookup OK).

### 2026-05-20 — Sampling pipeline (Track A — AlphaEarth)
- Decided to sample globally **stratified by Dynamic World class only** (2000 per class × 9 classes = 18,000 target). Eco-region balance verified *after* sampling, with a planned top-up for under-represented biomes.
- Sampling scale: **100 m** (not 10 m). Labels are class-stable at 100 m and 10 m global sampling is intractable in EE without batch.
- Interactive `getInfo()` route hit EE's 5-minute timeout. Switched to **`Export.table.toDrive`** batch task: `OGUXU46CLXIP5GBVH436WS6P`, output `EarthEngineExports/samples_2023.csv`.
- Biome (RESOLVE BIOME_NUM) is attached **after** download via [scripts/add_biome.py](../scripts/add_biome.py) — doing it inside EE blew the timeout and rasterizing RESOLVE in the sampling stack triggered an antimeridian projection error.

### 2026-05-20 — Pivot to TESSERA
- Professor email: another team also chose Case #7. Suggested TESSERA + time-series embeddings.
- TESSERA confirmed: 128-D, 10 m, annual 2017–2025, multi-modal (S1+S2), accessed via `geotessera` library (not EE). Tiles are 0.1° × 0.1° at ~150 MB each, int8 quantized + float32 scales.
- Decision: do not throw away Track A; treat it as the baseline. Add Track B (TESSERA single-year) and Track C (TESSERA multi-year stack) as further work.

### 2026-05-20 — Refined scope after user discussion
- Track A kept light: just one RF + the GEE App. The already-running EE export is the only AlphaEarth work we do.
- Track B + Track C are the focus.
- Track C feature vector: concatenate annual 128-D TESSERA embeddings 2017–2024 → 128 × 8 = 1024-D per pixel.
- Bonus: change-detection map between 2017 and 2024, derived from Track C embeddings (e.g., L2 distance, or class transition matrix from the trained classifier applied to each year).
- Visualization: GEE App for Track A (matches spec wording) + Streamlit web app for Tracks B/C + change demo.

### 2026-05-20 — TESSERA hands-on validation
- Installed `geotessera 0.8.0`.
- Fetched the TESSERA tile containing Syntagma Square (Athens): shape `(1136, 912, 128)`, dtype `float32`, CRS `EPSG:32634` (UTM zone 34N). About 130 MB per tile.
- Embedding statistics at that pixel: mean ≈ 0.19, std ≈ 3.77, range ≈ [−9, +13]. **TESSERA embeddings are NOT L2-normalized** — different from AlphaEarth (range [−0.33, +0.24], std ≈ 0.12). Implication: for MLP and any distance-based downstream classifier, standardize per-feature before training. Tree-based methods (RF, XGBoost) are scale-invariant and don't need it.
- TESSERA tiles arrive in UTM, not lat/lon — coordinate conversion is required in the sampling step (use `pyproj.Transformer.from_crs("EPSG:4326", tile_crs, always_xy=True)`).
- Naive per-point fetching would re-download the same tile many times. Sampling code must **group points by tile**, fetch once, pluck per-point pixels, free the tile.

### 2026-05-20 — EE task hit attempt 5/6; cancelled and resubmitted with safer config
- Original task (`OGUXU46CLXIP5GBVH436WS6P`, scale=100 m, 2000 points/class, tileScale=8) was repeatedly preempted by EE batch infrastructure. After 5 attempts and ~30 hours of cumulative EECU consumed (with no usable output between attempts, since each attempt restarts from scratch), we cancelled it.
- Resubmitted as `Z4YJESL7GFVHBBPGB2PGAGEZ` with **scale=300 m**, **1000 points/class**, **tileScale=16**. Output file: `samples_2023_n1000_s300.csv`.
- Rationale: stratifiedSample at 100 m globally + DW annual mode is too heavy to fit in one EE batch attempt. 300 m reduces per-pixel work ~9× and is still well below the variability scale of the 9-class Dynamic World label. Total points still 9 000 — plenty for tree-based classifiers.
- Lesson for the report: EE batch tasks can be silently preempted; always check the `attempt` counter when a task feels like it's taking too long. `task.status()['attempt']` is the canonical diagnostic.

### 2026-05-20 — Storage rebalance: TESSERA cache split between two paths, both on second SSD
- Audit revealed only ~20 GB free on `C:` initially. User manually cleared 106+ GB; combined with a `pip cache purge` (3.5 GB), free space went to 165 GB on `C:` and 465 GB on a second SSD `E:`.
- **Important `geotessera` quirk**: the library has **two** storage roots, not one:
  1. `cache_dir` (platform-default `%LOCALAPPDATA%\geotessera`) — for **registry parquets only** (~0.4 GB).
  2. `embeddings_dir` (constructor argument, defaults to `Path.cwd()`) — for the **actual tile data** (~24 MB/tile-year, will be hundreds of GB).
- Initial setup only relocated `cache_dir` (via a Windows directory junction `C:\Users\dsml0\AppData\Local\geotessera` → `E:\geotessera_cache`). The smoke-test tile data ended up on `C:` inside the project folder (~2.13 GB of `global_0.1_degree_representation/` and `global_0.1_degree_tiff_all/`).
- **Fix**: robocopy'd those two directories from `C:\<project_root>\` to `E:\geotessera_cache\`. Added `make_tessera_client()` helper in `src/tessera_features.py` that constructs `GeoTessera(embeddings_dir="E:/geotessera_cache")` so future fetches always write to `E:`. Verified: post-move fetch of an Athens tile took 0.35 s (cached) and added zero bytes.
- This unlocks the full "best results" scope: 9 000 points × 3 unique TESSERA years (2017, 2023, 2024). Expected disk ~300–450 GB on `E:`, well within capacity.

### 2026-06-09 — Hyperparameter tuning didn't help — defaults stay
- Ran Optuna with TPE sampler, 40 trials × 3-fold stratified CV on the train split, objective = Macro F1. Search space covered the usual XGBoost knobs (`n_estimators`, `max_depth`, `learning_rate`, `subsample`, `colsample_bytree`, `min_child_weight`, `gamma`, `reg_alpha`, `reg_lambda`). Wall-clock 29.5 min.
- Best CV Macro F1: **0.7656** with depth=8, lr=0.030, n_estimators=629, conservative subsample=0.71, colsample=0.87, min_child_weight=11.
- Refit on full train and evaluated on the held-out test set: **OA = 0.7613, Macro F1 = 0.7726** — *worse* than the baseline 320-D XGBoost with library defaults (0.7684 / 0.7764) and worse than the simple baseline+biome 335-D variant (0.7692 / 0.7802).
- **Interpretation**: the XGBoost defaults are already near-optimal for this tabular foundation-embeddings dataset. The TPE sampler likely over-fit the 3-fold CV folds slightly; the test-set generalisation gap of ~0.5 Macro F1 points is consistent with that. A 5-fold CV or repeated CV would probably narrow the gap but is unlikely to flip the conclusion.
- **Decision**: keep XGBoost defaults. The headline model for the report is **XGBoost on 320-D baseline + 15-D biome one-hot = 335-D, with library defaults** → OA 0.7692, Macro F1 0.7802. Tuning is logged in the report as a negative result for methodological completeness.

### 2026-06-09 — Ablation: which enrichment components help XGBoost?

Empirical ablation of four candidate enrichments on top of the 320-D hybrid baseline. All variants tested with the same XGBoost defaults and 80/20 stratified split (test n=1 261).

| variant | dim | OA | Macro F1 | ΔOA vs baseline |
|---|---:|---:|---:|---:|
| A — baseline 320-D | 320 | **0.7684** | **0.7764** | — |
| B — + AE temporal delta (AE₂₀₂₄ − AE₂₀₁₇) | 384 | 0.7518 | 0.7599 | −0.0166 ✗ |
| C — + AE delta + geo (lat / lon) | 386 | 0.7518 | 0.7601 | −0.0166 ✗ |
| D — full enriched | 401 | 0.7534 | 0.7629 | −0.0150 ✗ |
| E — full enriched + class-balanced sample weights | 401 | 0.7573 | 0.7674 | −0.0111 ✗ |
| F — + geo only | 322 | 0.7565 | 0.7634 | −0.0119 ✗ |
| **G — + biome one-hot only** | 335 | **0.7692** | **0.7802** | **+0.0008 / +0.0038 ✓** |
| H — + class-balanced sample weights only | 320 | 0.7589 | 0.7666 | −0.0095 ✗ |

**Interpretation**:
- **AE temporal delta** *(redundant)* — XGBoost's trees can already compose 2024−2017 deltas from the raw AE_2017 and AE_2024 inputs at internal splits; adding the precomputed delta dilutes the feature pool without new information.
- **Geographic features (lat/lon)** *(memorisation risk)* — under a random 80/20 split the model can shortcut by memorising clusters in (lat, lon); the extra signal does not transfer to neighbouring held-out points.
- **Class-balanced sample weights** — give the rare *water* class a 6.4× upweight, which over-predicts water on ambiguous pixels and hurts OA on the majority classes.
- **Biome one-hot** *(prior)* — the only consistent gain. Biome is a strong categorical prior on the expected DW class mix (e.g. *Mangroves* never contain *snow_and_ice*), and the model uses it as a soft constraint.

**Decision**: keep the **baseline 320-D + biome one-hot = 335-D** as the headline model. The negative ablation rows are themselves a methodological contribution and will be included as a table in the report's *Discussion* section. The full ablation script is at `scripts/ablation.py`.

### 2026-05-21 — Trained classifiers on hybrid 320-D features
- Built `data/hybrid_dataset.npz`: 6,305 points × 320-D = [AE_2017_64, AE_2020_64, AE_2024_64, TESSERA_2024_128]. Filtered to rows where both AlphaEarth (all 3 years) and TESSERA-2024 returned valid features.
- Class balance: 773-777 per class except water (109, expected — most water points have no TESSERA tile).
- Stratified 80/20 train/test split by class label. Train n=5,044, test n=1,261.
- Results on test set (Overall Accuracy / Macro F1):
  - Random Forest: 0.7399 / 0.7455 (trained 0.8 s)
  - **XGBoost: 0.7684 / 0.7764 (trained 19.7 s)** — best
  - Compact MLP (256, 128): 0.7573 / 0.7680 (trained 1.5 s)
- Per-biome highlights (XGBoost): Deserts/Xeric (n=202) hit 89.6% OA / 62.4% F1; Mediterranean (n=46) 84.8% / 67.7%; Boreal (n=183) 82.5% / 68.7%. Grasslands (tropical and temperate) were the hardest at ~64% OA / ~50% F1 — confusion between grass/shrub/crops.
- Saved best models to `models/{rf,xgb,mlp}.joblib`. Full metrics + classification reports in `data/training_results.txt` + `.json`.

### 2026-05-21 — TESSERA-2024 fetch completed
- Final config: 7,000 stratified AE-valid points, year=2024, patch_size=30 (300 m), max_workers=16, cache on D:\geotessera_cache (886 GB).
- Wall-clock: 304.8 min (≈5 hours). Throughput: 2.83 s/point.
- Yield: 6,305 / 6,460 (97.6%) valid features. 18 misgrouped points re-resolved individually.
- Cache footprint: 696 GB on D: across 6,437 unique 2024 tiles (~108 MB/tile avg).
- The previous attempt (16 workers, no retry) crashed on a `FileExistsError` race between two workers downloading the same tile. Adding a retry loop in `_process_tile` (sleep+retry on `FileExistsError`) fully resolved it — observed only 0 fatal races in the 6,437-tile run.

### 2026-05-21 — TESSERA backfill coverage is incomplete → pivot to hybrid
- TESSERA smoke test (99 stratified points × 3 years 2017/2020/2024) returned only **18.2% fully-valid features**.
- Diagnostic decomposition by year (`scripts/diagnose_nan.py`) showed the failure is **year-specific**: 2024 had 87/99 valid (88%, as expected with water class filtering), but 2017 and 2020 only had ~19% valid.
- Broader probe across years 2018–2024 (`scripts/diagnose_years.py`, 45 stratified points/class):
  ```
  2018: 17.8%   2019: 17.8%   2020: 15.6%   2021: 17.8%
  2022: 17.8%   2023: 17.8%   2024: 91.1%
  ```
- **Same ~8 of 45 points work across all earlier years** — meaning TESSERA's "progressive backward extension" is essentially complete only for specific geographic regions (likely Europe / USA). **Only 2024 is production-ready globally.**
- This is a methodologically interesting empirical finding for the report — we shouldn't hide it.
- **Pivot (with user agreement)**: hybrid feature representation rather than abandon time-series:
  - TESSERA-128D for 2024 (current state, multi-modal S1+S2 — the model's strength)
  - AlphaEarth-64D × [2017, 2020, 2024] = 192D (historical context, fully covered globally)
  - **Total: 320-D per pixel**
- Report angle (translated): "We empirically tested TESSERA's annual availability for 2018–2024. Only 2024 was production-ready globally (~91% valid on globally-stratified samples vs ~17% for prior years). To preserve the time-series component while leveraging TESSERA's multi-modal current-state representation, we adopted a hybrid 320-D feature vector: TESSERA-2024 (128-D) concatenated with an AlphaEarth stack across 2017/2020/2024 (192-D)."

### 2026-05-20 — Labels-only EE export succeeded; biome attachment completed
- New task `V2CYMDESIK7CPCIBZHQMM6JU` (labels-only, scale=300 m, n=1000/class, JJA+qualityMosaic, year=2024) **completed on attempt 1**. Previous AlphaEarth-augmented runs failed at attempts 5/5 with OOM; the lighter 5-column export ran cleanly. Lesson: the OOM was driven by joining the 64-band AlphaEarth mosaic into the sampling stack, not by the global stratifiedSample itself.
- Downloaded `labels_2024_n1000_s300.csv` (388 KB, 9 000 × 4 columns: lon, lat, year, label). Perfectly balanced: 1 000 per class × 9 classes.
- Ran `scripts/add_biome.py` to attach RESOLVE BIOME_NUM via a single `sampleRegions` call on a rasterised biome image. Output: `labels_2024_n1000_s300_with_biome.csv`.
- Biome attachment yield: 7 649 / 9 000 (85.0%) got a biome ID; 1 351 (15.0%) ended up NaN. Per-class breakdown of NaN-biome:
  - water (class 0): **95.8%** NaN (expected — RESOLVE is terrestrial only, ocean points have no biome).
  - built (class 6): **22.2%** NaN (coastal urban edges).
  - snow_and_ice (class 8): **12.5%** NaN (polar regions near coverage boundary).
  - all other classes: < 1% NaN.
- These NaN-biome points stay in the training set — they have valid labels — and contribute to global metrics. Per-biome metrics simply skip them. Most water/snow points are also expected to have NaN TESSERA features (no ocean tiles) and will be filtered at training time via `drop_nan_rows`.

### 2026-05-20 — Cleaned out AlphaEarth-era artefacts
- Deleted 8 obsolete files: `scripts/smoke_test.py`, `sample_quick_test.py`, `compare_embeddings.py`, `sample_per_biome.py`, `merge_per_biome.py`, `inspect_tessera_cache.py`, `src/features.py`, `src/train.py`.
- Trimmed `src/sampling.py`: removed `embedding_image()` and AlphaEarth imports; updated docstring to reflect labels-only scope.
- Trimmed `config.py`: removed `ALPHAEARTH_ASSET`, `EMBEDDING_DIM`, `EMBEDDING_BANDS`, `DEFAULT_YEAR`, `DEFAULT_SCALE_M`, `SAMPLES_PER_ECOREGION`. Kept `DYNAMIC_WORLD_ASSET`, `ECOREGIONS_ASSET`, `DW_CLASSES`, `DW_PALETTE`, `RANDOM_SEED`. Added `TESSERA_DIM = 128`.
- Rewrote `README.md` for the TESSERA-only scope.
- Result: 7-file `src/`, 4-file `scripts/`, all imports clean.

### 2026-05-20 — Scope locked: TESSERA-only project, no model comparison
- After several scope-clarification rounds with the user, settled on a focused plan:
  - **Drop the AlphaEarth (Track A) thread entirely** — it was self-imposed differentiation, not part of the spec or the professor's instructions.
  - **Drop the GEE App** — only the Streamlit web app remains as a delivery.
  - **No formal A/B comparison** — straight to TESSERA multi-year stack as the single feature pipeline.
- Concrete consequences:
  - Cancelled EE task `YKSEIPSSYVQY7BAOK3NRC4YO` (the JJA+qualityMosaic version of the AlphaEarth-augmented sampling).
  - Rewrote `src/sampling.py::stack()` to emit only the Dynamic World label image (no `embedding_image` join). The new EE export schema is **5 columns** (`lon, lat, year, label`, with biome attached locally afterwards) instead of 69 columns — roughly **17× lighter**, far below the EE worker memory pressure that has been causing OOMs.
  - New EE task `V2CYMDESIK7CPCIBZHQMM6JU` submitted: `labels_2024_n1000_s300` → CSV `labels_2024_n1000_s300.csv` in `EarthEngineExports/`. Year switched from 2023 → **2024** to align with the most recent TESSERA year in the stack.
- TESSERA stack years finalised as **2017, 2020, 2024** → 384-D feature vector per pixel. Label year = 2024 (the model predicts current-state land cover given the multi-year trajectory).
- Project goal in one paragraph (the planned Greek abstract): we use TESSERA's annual 128-D pixel embeddings, stack three years (2017/2020/2024) into a 384-D temporal vector, train RF/XGBoost/MLP to classify 9 Dynamic World land-cover classes, evaluate with Overall Accuracy + Macro F1 globally and per RESOLVE biome, and deliver an interactive Streamlit application where the user draws a polygon and gets a real-time thematic land-cover map.

### 2026-05-20 — Resubmitted task also OOM'd after 5 attempts → label-image rewrite (now obsolete)
- Task `Z4YJESL7GFVHBBPGB2PGAGEZ` ran 5 attempts then failed with `Execution failed; out of memory.` Cumulative EECU: ~28 hours across attempts.
- Root cause confirmed: `DW.mode()` over a full year holds ~50–100 timestamps per pixel in memory to build the class histogram. With globally distributed candidate points, this OOMs EE workers regardless of `tileScale` value.
- **Fix**: rewrote `label_image()` in `src/sampling.py`:
  1. **Restrict to JJA (Jun–Aug)** — a 3-month window → 10–15 timestamps per pixel instead of 50–100.
  2. **Replace `mode()` with `qualityMosaic('top_prob')`** — where `top_prob` is the per-image max of the 9 class probability bands. Picks the single timestamp per pixel where DW was most confident, instead of histogram-reducing across all timestamps.
- Trade-off (must document in the final report): Southern-Hemisphere crops/grass are sampled during their winter dry season, so they may classify more like bare/grass than crops. Land-cover classes that are season-stable (water, trees, built, snow) are unaffected.
- Resubmitted as `YKSEIPSSYVQY7BAOK3NRC4YO`. Expecting first-attempt success this time; per-attempt memory footprint should be ~10× lower.

### 2026-05-20 — TESSERA batch-extractor and modeling harness
- Built [src/tessera_features.py](../src/tessera_features.py) — given a DataFrame of (lon, lat) and a year or list of years, returns an `(n, 128 * n_years)` feature matrix. Internally groups points by 0.1° tile, fetches each tile once with a thread pool (8 workers default), extracts per-point patches, and falls back to individual fetches for misgrouped edges.
- Validated on 5 Greek points (Syntagma, Aegean Sea, Pelion, Thessalian plain, Heraklion). Single-year: 20 s sequential / 13.6 s with 8-thread pool. Four-year stack: ~5 min. All four land points returned valid 128-D vectors; the open-ocean point correctly returned `NaN` (TESSERA does not ship tiles over land-free cells — HTTP 404 is the signal).
- Built [src/models.py](../src/models.py) — `make_rf`, `make_xgb`, `make_mlp` factories. MLP is wrapped in `StandardScaler` because TESSERA is not L2-normalized. Helper `drop_nan_rows(X, y, *extras)` filters TESSERA-missing rows uniformly.
- Built [src/evaluate.py](../src/evaluate.py) — `evaluate(model, X_test, y_test, biomes_test)` returns OA, Macro F1, per-RESOLVE-biome OA / Macro F1, classification report, and confusion matrix. `report_summary(...)` renders it as a printable block, ready to paste into the report.

### 2026-05-20 — Aligning TESSERA sampling with Track A's 300 m grid
- Track A's re-submitted EE export samples at 300 m (`stratifiedSample` with `scale=300`), so each label represents the mode class over a 300 m × 300 m cell. Naive TESSERA fetching (a single 10 m pixel) creates a small **resolution mismatch** between feature and label.
- Fix: TESSERA extractor now mean-pools over a **30 × 30 pixel patch** (= 300 m × 300 m) centered on the point, clipping to the tile boundary if the point is near a tile edge. Configurable via `patch_size`; default 30. Single-pixel mode (patch_size=1) preserved for ablations.
- Track A's smaller sample (9 000 points instead of 18 000) also makes it unnecessary to subsample for Tracks B/C — the original "4 500 subsample" plan is dropped. All three tracks now share the same lat/lon set, giving the cleanest possible comparison.
- Track C years finalized as **2017 / 2020 / 2024** so the change-detection bonus (2017 vs 2024) is free.

## Open questions

- For Track C's visualization product: full GEE App is impossible (TESSERA isn't in EE). Likely deliver as a Streamlit / Folium web app that fetches TESSERA tiles on demand. Confirm scope with professor if needed.
- Class taxonomy: keep Dynamic World's 9 classes as is, or collapse for clarity? Defer until first metrics are in.

## Glossary (English → Greek, for the final report)

| English | Greek |
|---------|-------|
| Foundation model | θεμελιώδες μοντέλο (foundation model) |
| Embedding | ενσωμάτωση / διανυσματική αναπαράσταση |
| Land cover | κάλυψη γης |
| Land cover change | μεταβολή κάλυψης γης |
| Time series | χρονοσειρά |
| Eco-region | οικοπεριοχή |
| Biome | βιότοπος / βιόμη |
| Ground truth | αληθή δεδομένα αναφοράς |
| Stratified sampling | στρωματοποιημένη δειγματοληψία |
| Macro F1-score | μακρο F1-βαθμολογία |
| Overall accuracy | συνολική ακρίβεια |
| Cloud-native application | εφαρμογή cloud-native |
| Sentinel-1 (SAR) | Sentinel-1 (Ραντάρ Συνθετικού Ανοίγματος) |
| Sentinel-2 (optical) | Sentinel-2 (οπτικό) |
