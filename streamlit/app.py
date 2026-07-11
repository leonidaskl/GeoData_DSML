"""Streamlit app for Planetary Land Cover via TESSERA + AlphaEarth.

Primary tab:
  - Folium map with a draw tool. The user draws a polygon (or rectangle), hits
    "Classify", and the area is repainted as a thematic land-cover map using
    the hybrid (AlphaEarth-stack + TESSERA-2024) -> XGBoost pipeline.

Secondary tab:
  - Per-biome metrics + confusion matrix from the training/test set evaluation.

Run with:  streamlit run streamlit/app.py
"""
from __future__ import annotations

import base64
import json
import os
import sys
import time
from pathlib import Path

import folium
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv
from streamlit_folium import st_folium


def make_hexagon_polygon(center_lat: float, center_lon: float, radius_km: float) -> dict:
    """Regular hexagon polygon centred on (lat, lon), `radius_km` to each vertex.

    Returned as a GeoJSON `Polygon` geometry (counter-clockwise, closed ring).
    Hexagon area = (3 * sqrt(3) / 2) * r² ≈ 2.598 * r².
    """
    m_per_deg_lat = 111_132.0
    m_per_deg_lon = 111_320.0 * np.cos(np.radians(center_lat))
    r_lat = (radius_km * 1000.0) / m_per_deg_lat
    r_lon = (radius_km * 1000.0) / m_per_deg_lon
    coords = []
    for i in range(6):
        # Start at the top (90°), step 60° each vertex
        angle = np.radians(90 - 60 * i)
        lon = center_lon + r_lon * np.cos(angle)
        lat = center_lat + r_lat * np.sin(angle)
        coords.append([lon, lat])
    coords.append(coords[0])
    return {"type": "Polygon", "coordinates": [coords]}


def hexagon_area_km2(radius_km: float) -> float:
    """Area of the regular hexagon with circumradius `radius_km`, in km²."""
    return 1.5 * np.sqrt(3) * radius_km ** 2

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from config import DW_CLASSES, DW_PALETTE  # noqa: E402
from src.evaluate import BIOME_NAMES  # noqa: E402

DATA = REPO_ROOT / "data"
MODELS = REPO_ROOT / "models"

st.set_page_config(
    page_title="Planetary Land Cover via TESSERA",
    layout="wide", page_icon="🛰️",
)

# Hide the Leaflet attribution bar (visual cleanliness for the demo).
st.markdown(
    "<style>"
    ".leaflet-control-attribution{display:none !important;}"
    "</style>",
    unsafe_allow_html=True,
)


# ---- Resource caching ---------------------------------------------------
@st.cache_resource
def get_model(name: str, tessera_only: bool = False):
    """Load a trained classifier. `tessera_only=True` picks the 128-D
    deployment model that doesn't need any EE access at inference time."""
    suffix = "_tessera_only" if tessera_only else ""
    return joblib.load(MODELS / f"{name}{suffix}.joblib")


@st.cache_resource
def get_tessera_client():
    from src.tessera_features import make_tessera_client
    return make_tessera_client()


@st.cache_data(show_spinner=False, max_entries=64)
def cached_predict(center_lat: float, center_lon: float, radius_km: int,
                    spacing_m: int, model_name: str):
    """Memoised wrapper around `predict_aoi` keyed on primitive AOI params.

    Repeat clicks on the same area + same settings return instantly from
    Streamlit's per-session cache (no TESSERA reload, no XGBoost predict).
    """
    from src.inference import predict_aoi
    poly = make_hexagon_polygon(center_lat, center_lon, radius_km)
    model = get_model(model_name, tessera_only=True)
    gt = get_tessera_client()
    return predict_aoi(poly, model, spacing_m=spacing_m, gt=gt)


@st.cache_data
def load_test_predictions() -> pd.DataFrame:
    d = np.load(DATA / "test_predictions.npz")
    df = pd.DataFrame({
        "lon": d["lon"], "lat": d["lat"],
        "y_true": d["y_true"], "y_pred": d["y_pred"],
        "biome": d["biome"], "correct": d["correct"],
    })
    df["class_pred"] = df["y_pred"].map(DW_CLASSES)
    df["class_true"] = df["y_true"].map(DW_CLASSES)
    df["biome_name"] = df["biome"].map(
        lambda b: BIOME_NAMES.get(int(b), "Unknown") if pd.notna(b) else "No biome"
    )
    return df


@st.cache_data
def load_metrics_json() -> dict:
    with open(DATA / "training_results.json", encoding="utf-8") as f:
        return json.load(f)


# ---- Header -------------------------------------------------------------
st.title("🛰️ Planetary Land Cover via TESSERA Multi-Year Embeddings")
st.caption("Hybrid feature representation (AlphaEarth 2017/2020/2024 + TESSERA 2024 = 320-D)"
           " · XGBoost classifier · 9 Dynamic World land-cover classes")

tab_classify, tab_metrics, tab_confusion, tab_about = st.tabs(
    ["🗺️ Classify an area", "📊 Per-biome metrics",
     "🎯 Confusion matrix", "ℹ️ About"]
)


# ============================================================
# TAB 1: Draw polygon -> classify -> coloured overlay
# ============================================================
with tab_classify:
    st.sidebar.header("Classifier settings")
    model_name = st.sidebar.selectbox(
        "Model", ["xgb", "rf", "mlp"], index=0,
        format_func=lambda s: {"xgb": "XGBoost (best)", "rf": "Random Forest", "mlp": "MLP"}[s],
    )
    aoi_radius_km = st.sidebar.slider(
        "AOI radius (km)", 1, 12, 3, step=1,
        help="Radius (centre → vertex) of the hexagonal AOI placed at each click.",
    )
    area_km2 = hexagon_area_km2(aoi_radius_km)
    st.sidebar.caption(
        f"Hexagon area: **{area_km2:.0f} km²**"
        + ("  ⚠ large AOI — cold-cache inference may take several minutes."
           if area_km2 > 150 else "")
    )
    spacing_m = st.sidebar.slider(
        "Grid spacing (m)", 100, 1000, 500, step=100,
        help="Smaller = more detail but more network / cache work.",
    )
    overlay_opacity = st.sidebar.slider("Overlay opacity", 0.1, 1.0, 0.7, step=0.05)

    st.sidebar.markdown("---")
    st.sidebar.markdown("**Class legend**")
    for cls_id, cls_name in DW_CLASSES.items():
        colour = "#" + DW_PALETTE[cls_id]
        st.sidebar.markdown(
            f"<span style='background:{colour};padding:2px 8px;border-radius:3px;color:white;'>"
            f"{cls_id} — {cls_name}</span>",
            unsafe_allow_html=True,
        )

    # Load the TESSERA-only deployment model (no EE calls needed).
    model = get_model(model_name, tessera_only=True)
    gt = get_tessera_client()
    st.caption("Click anywhere on the satellite map to place a square AOI centred on the "
                "click. Adjust the side length on the sidebar. Then press **Classify**.")

    # Session state
    for key in ("click_lat", "click_lon", "click_key", "result", "timing"):
        if key not in st.session_state:
            st.session_state[key] = None

    # Derive the polygon (if there is a click) from the current sidebar size
    polygon_geom = None
    if st.session_state.click_lat is not None:
        polygon_geom = make_hexagon_polygon(
            st.session_state.click_lat,
            st.session_state.click_lon,
            aoi_radius_km,
        )

    col_map, col_info = st.columns([3, 1])

    with col_map:
        # Satellite base map (Esri World Imagery)
        m = folium.Map(
            location=[st.session_state.click_lat or 37.98,
                       st.session_state.click_lon or 23.73],
            zoom_start=7 if st.session_state.click_lat is None else 10,
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
            attr="Tiles &copy; Esri",
        )
        # Place-name labels overlay so the user can orient on dark satellite
        folium.TileLayer(
            tiles="https://server.arcgisonline.com/ArcGIS/rest/services/Reference/World_Boundaries_and_Places/MapServer/tile/{z}/{y}/{x}",
            attr="Esri", name="Place labels", overlay=True, control=False,
        ).add_to(m)

        # Outline the click-derived AOI in white (visible on dark satellite)
        if polygon_geom is not None:
            coords = polygon_geom["coordinates"][0]
            folium.Polygon(
                locations=[[c[1], c[0]] for c in coords],
                color="#ffffff", weight=3, fill=False, dash_array="6,6",
            ).add_to(m)

        # Result overlay (if any)
        if st.session_state.result is not None:
            from src.inference import predictions_to_png
            res = st.session_state.result
            # Use the stored polygon to crisply mask the overlay to the hexagon.
            # `getattr` keeps backward-compat with results saved in session_state
            # before `polygon_geom` was added to AOIPrediction.
            png = predictions_to_png(
                res.pred, scale=8,
                polygon_geom=getattr(res, "polygon_geom", None) or polygon_geom,
                bbox=res.bbox,
            )
            data_url = "data:image/png;base64," + base64.b64encode(png).decode("ascii")
            bounds = [[res.bbox[1], res.bbox[0]], [res.bbox[3], res.bbox[2]]]
            folium.raster_layers.ImageOverlay(
                image=data_url, bounds=bounds, opacity=overlay_opacity,
                mercator_project=False,
            ).add_to(m)
            m.fit_bounds(bounds, padding=(20, 20))

        # Single light basemap -- no layer toggle needed
        map_event = st_folium(m, width=None, height=620,
                              returned_objects=["last_clicked"])

        # Detect new clicks (compare to last processed key)
        if map_event and map_event.get("last_clicked"):
            c = map_event["last_clicked"]
            new_key = (round(c["lat"], 6), round(c["lng"], 6))
            if new_key != st.session_state.click_key:
                st.session_state.click_key = new_key
                st.session_state.click_lat = c["lat"]
                st.session_state.click_lon = c["lng"]
                st.session_state.result = None  # invalidate previous result
                st.session_state.timing = None
                st.rerun()

    with col_info:
        if polygon_geom is None:
            st.markdown("### Click anywhere on the map")
            st.info("No AOI placed yet — click on the satellite map to place one.")
        else:
            st.markdown("### Current AOI")
            est_cells = int(area_km2 / ((spacing_m / 1000) ** 2))
            st.markdown(
                f"- **Centre:** `{st.session_state.click_lat:.4f}, "
                f"{st.session_state.click_lon:.4f}`\n"
                f"- **Shape:** regular hexagon, radius {aoi_radius_km} km\n"
                f"- **Area:** {area_km2:.0f} km²\n"
                f"- **Grid cells (≈):** {est_cells:,}"
            )

            if st.button("🎨 Classify this AOI", type="primary",
                           use_container_width=True):
                t0 = time.time()
                with st.spinner("Sampling features and classifying… "
                                "(10s – a few minutes depending on cache)"):
                    result = cached_predict(
                        center_lat=float(st.session_state.click_lat),
                        center_lon=float(st.session_state.click_lon),
                        radius_km=int(aoi_radius_km),
                        spacing_m=int(spacing_m),
                        model_name=model_name,
                    )
                st.session_state.result = result
                st.session_state.timing = time.time() - t0
                st.rerun()

        # Result stats
        if st.session_state.result is not None:
            r = st.session_state.result
            st.success(f"Done in {st.session_state.timing:.1f}s")
            st.markdown(
                f"- Grid cells: **{r.n_grid:,}**\n"
                f"- In polygon: **{r.n_in_polygon:,}**\n"
                f"- Valid (features OK): **{r.n_valid:,}**"
            )
            if r.class_counts:
                st.markdown("**Class breakdown**")
                rows = [
                    {"#": cls,
                     "class": DW_CLASSES[cls],
                     "cells": cnt,
                     "%": 100 * cnt / max(1, r.n_valid)}
                    for cls, cnt in sorted(r.class_counts.items(), key=lambda x: -x[1])
                ]
                df_cls = pd.DataFrame(rows)
                st.dataframe(df_cls, hide_index=True, use_container_width=True,
                             column_config={"%": st.column_config.NumberColumn(format="%.1f")})

        # Reset everything (proper fix)
        if st.button("🗑️ Reset AOI", use_container_width=True):
            for k in ("click_lat", "click_lon", "click_key", "result", "timing"):
                st.session_state[k] = None
            st.rerun()


# ============================================================
# TAB 2: Per-biome metrics
# ============================================================
with tab_metrics:
    st.subheader("Per-biome accuracy (RESOLVE Ecoregions 2017)")
    metrics = load_metrics_json()
    rows = []
    for model_n, m in metrics.items():
        for biome_id, b in m.get("per_biome", {}).items():
            rows.append({
                "model": model_n.upper(),
                "biome_id": int(biome_id),
                "biome": b["name"],
                "n": b["n"], "OA": b["oa"], "Macro F1": b["macro_f1"],
            })
    pb = pd.DataFrame(rows)
    if pb.empty:
        st.warning("No per-biome data found.")
    else:
        st.markdown("**XGBoost (best model)**")
        xgb_pb = pb[pb["model"] == "XGB"].sort_values("OA", ascending=False)
        st.dataframe(
            xgb_pb[["biome_id", "biome", "n", "OA", "Macro F1"]].set_index("biome_id"),
            use_container_width=True,
            column_config={"OA": st.column_config.NumberColumn(format="%.3f"),
                            "Macro F1": st.column_config.NumberColumn(format="%.3f")},
        )
        fig = px.bar(
            xgb_pb.sort_values("OA"), x="OA", y="biome",
            color="OA", orientation="h", color_continuous_scale="viridis",
            title="XGBoost Overall Accuracy by biome",
        )
        fig.update_layout(height=400, yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Model comparison (overall)**")
        overall = pd.DataFrame([
            {"model": k.upper(),
             "Overall Accuracy": v["overall_accuracy"],
             "Macro F1": v["macro_f1"]}
            for k, v in metrics.items()
        ])
        st.dataframe(overall.set_index("model"), use_container_width=True,
                     column_config={"Overall Accuracy": st.column_config.NumberColumn(format="%.4f"),
                                    "Macro F1": st.column_config.NumberColumn(format="%.4f")})

    st.markdown("---")
    st.subheader("Test-set predictions on a world map")
    df = load_test_predictions()
    map_mode = st.radio("Colour by",
                         ["Predicted class", "Correctness"], horizontal=True)
    m2 = folium.Map(location=[20, 10], zoom_start=2, tiles="cartodbpositron")
    for _, row in df.iterrows():
        if map_mode == "Predicted class":
            colour = "#" + DW_PALETTE[int(row.y_pred)]
            popup = (f"<b>Pred:</b> {row.class_pred}<br>"
                     f"<b>True:</b> {row.class_true}<br>"
                     f"<b>Biome:</b> {row.biome_name}")
        else:
            colour = "#1a9850" if row.correct else "#d73027"
            popup = (f"{'✓' if row.correct else '✗'} "
                     f"P:{row.class_pred} / T:{row.class_true}")
        folium.CircleMarker(
            location=[row.lat, row.lon],
            radius=3, fill=True, fill_color=colour, fill_opacity=0.85,
            color=colour, weight=0, popup=folium.Popup(popup, max_width=250),
        ).add_to(m2)
    st_folium(m2, width=None, height=520, returned_objects=[])


# ============================================================
# TAB 3: Confusion matrix
# ============================================================
with tab_confusion:
    from sklearn.metrics import confusion_matrix
    df = load_test_predictions()
    cm = confusion_matrix(df["y_true"], df["y_pred"], labels=list(DW_CLASSES.keys()))
    cm_norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    class_labels = [DW_CLASSES[i] for i in DW_CLASSES.keys()]
    fig = px.imshow(
        cm_norm, x=class_labels, y=class_labels,
        labels={"x": "Predicted", "y": "True", "color": "row-normalised"},
        color_continuous_scale="Blues", title="Confusion matrix (row-normalised)",
        text_auto=".2f",
    )
    fig.update_layout(height=600)
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# TAB 4: About
# ============================================================
with tab_about:
    st.markdown("""
### Project context

Master's project for **«Διαχείριση και Επεξεργασία Μεγάλων Δεδομένων Παρατήρησης Γης»**,
based on Example Case #7 with the supervisor-suggested pivot to **TESSERA** + **multi-year embeddings**.

### Feature representation (320-D per pixel)

| Component | Source | Dimensions |
|---|---|---|
| AlphaEarth 2017 | Earth Engine | 64 |
| AlphaEarth 2020 | Earth Engine | 64 |
| AlphaEarth 2024 | Earth Engine | 64 |
| **TESSERA 2024 (S1 + S2)** | **`geotessera`** | **128** |
| **Total** | | **320** |

### Why hybrid

Empirical testing (45 globally-stratified points × 7 years) showed that
TESSERA's *backward extension* covers only ~17 % of globally-stratified
points for 2017–2023, vs ~91 % for 2024. We therefore use AlphaEarth
(fully covered 2017–2024) for the historical stack and TESSERA for the
rich 2024 current-state vector.

### Training

- 6 305 globally-stratified Dynamic World labels (JJA 2024 `qualityMosaic`)
- RESOLVE Ecoregions 2017 attached for stratified evaluation
- Stratified 80/20 train/test split
- Best model: **XGBoost** — 76.84 % OA, 77.64 % Macro F1 on the held-out test set

Full methodology log is at `report/journal.md`.
""")
