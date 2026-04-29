"""Generate scatter plot and world map PNGs for the slide deck.

Usage (from repo root):
    conda run -n invisible python slides/make_images.py

Outputs:
    slides/img/language_scatter.png
    slides/img/language_map.png   (overwrites existing)
"""

from __future__ import annotations

from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data/weekly/invisible_language_metrics.csv"
ETHNOLOGUE_PATH = ROOT / "data/ethnologue_28/Table_of_Languages.tab"
IMG_DIR = Path(__file__).resolve().parent / "img"
IMG_DIR.mkdir(exist_ok=True)

# ── Constants (mirrored from home.py) ─────────────────────────────────────────

RAW_METRIC_COLUMNS = {
    "Web": "CC_Page_Percent",
    "Models": "hf_models",
    "Data": "hf_datasets",
    "Archives": "olac_resources",
}
VISIBILITY_COLUMNS = {
    "Overall": "Visibility_Overall",
    "Web": "Visibility_Web",
    "Models": "Visibility_Models",
    "Data": "Visibility_Data",
    "Archives": "Visibility_Archives",
}
NEED_SMOOTHING = 0.01

alt.data_transformers.disable_max_rows()

# ── Data helpers ──────────────────────────────────────────────────────────────


def compute_support_need(l1_users, endangerment, smoothing=NEED_SMOOTHING):
    log_l1 = np.log10(l1_users.clip(lower=0) + 1)
    spread = log_l1.max() - log_l1.min()
    l1_norm = (log_l1 - log_l1.min()) / spread if spread > 0 else 0.0
    endanger_norm = endangerment.clip(lower=0, upper=10) / 10.0
    return np.sqrt((l1_norm + smoothing) * (endanger_norm + smoothing))


def to_probability(series):
    values = pd.to_numeric(series, errors="coerce").fillna(0.0).clip(lower=0.0)
    total = values.sum()
    return values / total if total > 0 else pd.Series(0.0, index=values.index)


def log2_ratio_from_probabilities(p_num, p_den, raw_num, raw_den):
    positives = np.concatenate([p_num[p_num > 0].to_numpy(), p_den[p_den > 0].to_numpy()])
    epsilon = float(positives.min()) / 2.0 if positives.size > 0 else 1e-12
    log2_ratio = np.log2((p_num + epsilon) / (p_den + epsilon))
    both_zero = (pd.to_numeric(raw_num, errors="coerce").fillna(0.0) <= 0) & \
                (pd.to_numeric(raw_den, errors="coerce").fillna(0.0) <= 0)
    return log2_ratio.where(~both_zero, 0.0)


# ── Load & process ────────────────────────────────────────────────────────────

df = pd.read_csv(DATA_PATH)

# Remove sign languages
if ETHNOLOGUE_PATH.exists():
    meta = pd.read_csv(
        ETHNOLOGUE_PATH, sep="\t",
        usecols=["ISO_639", "Language_Name", "Uninverted_Name", "Classification", "Family"],
    )
    sign_mask = meta[["Language_Name", "Uninverted_Name", "Classification", "Family"]].apply(
        lambda col: col.astype(str).str.contains(r"\bsign(?:ed)?\b", case=False, na=False, regex=True)
    ).any(axis=1)
    sign_isos = set(meta.loc[sign_mask, "ISO_639"].dropna().astype(str))
    df = df.loc[~df["ISO_639"].astype(str).isin(sign_isos)].reset_index(drop=True)

# Coerce numerics
for col in ["L1_Users"] + list(RAW_METRIC_COLUMNS.values()):
    df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0).clip(lower=0.0)
df["Endangerment_Score"] = pd.to_numeric(df["Endangerment_Score"], errors="coerce").fillna(0.0).clip(0, 10)

# Visibility scores
df["_Need"] = compute_support_need(df["L1_Users"], df["Endangerment_Score"])
p_need = to_probability(df["_Need"])
for key, col in RAW_METRIC_COLUMNS.items():
    df[VISIBILITY_COLUMNS[key]] = log2_ratio_from_probabilities(
        to_probability(df[col]), p_need, df[col], df["_Need"]
    )
df[VISIBILITY_COLUMNS["Overall"]] = df[[VISIBILITY_COLUMNS[k] for k in RAW_METRIC_COLUMNS]].median(axis=1)

df["Language_Display"] = df["Language"].fillna(df.get("ISO_639", ""))
df = df.sort_values(VISIBILITY_COLUMNS["Overall"], ascending=True, ignore_index=True)

# Merge geo
if ETHNOLOGUE_PATH.exists():
    geo = pd.read_csv(
        ETHNOLOGUE_PATH, sep="\t",
        usecols=["ISO_639", "Latitude", "Longitude", "Family", "Countries"],
    )
    geo["Latitude"] = pd.to_numeric(geo["Latitude"], errors="coerce")
    geo["Longitude"] = pd.to_numeric(geo["Longitude"], errors="coerce")
    geo["Countries"] = pd.to_numeric(geo["Countries"], errors="coerce").fillna(1)
    geo = geo.drop_duplicates(subset=["ISO_639"])
    df = df.merge(geo[["ISO_639", "Latitude", "Longitude", "Family", "Countries"]], on="ISO_639", how="left")

df["Countries"] = df["Countries"].fillna(1).clip(lower=1)
df["_log_l1"] = np.log10(df["L1_Users"].clip(lower=1))

print(f"Loaded {len(df):,} languages.")

# ── Scatter plot ──────────────────────────────────────────────────────────────

scatter_cols = [
    "Language_Display", "ISO_639", "L1_Users", "Countries", "_log_l1",
    "Endangerment_Score", "CC_Page_Percent", "hf_datasets", "hf_models",
    "olac_resources", VISIBILITY_COLUMNS["Overall"],
]
sdf = df[[c for c in scatter_cols if c in df.columns]].copy()

hline = (
    alt.Chart(pd.DataFrame({"y": [0]}))
    .mark_rule(strokeDash=[6, 4], color="#999", size=1)
    .encode(y="y:Q")
)
scatter = (
    alt.Chart(sdf)
    .mark_circle(opacity=0.7, stroke="white", strokeWidth=0.3)
    .encode(
        x=alt.X("_log_l1:Q", title="log₁₀(L1 Speakers)",
                axis=alt.Axis(grid=True, gridOpacity=0.3)),
        y=alt.Y(f"{VISIBILITY_COLUMNS['Overall']}:Q", title="Overall Visibility Score",
                axis=alt.Axis(grid=True, gridOpacity=0.3)),
        size=alt.Size("Countries:Q", scale=alt.Scale(range=[20, 400]),
                      legend=alt.Legend(title="Countries", orient="right")),
        color=alt.Color(
            f"{VISIBILITY_COLUMNS['Overall']}:Q",
            scale=alt.Scale(scheme="redblue", domainMid=0, reverse=False),
            legend=alt.Legend(title="Visibility", orient="right", offset=80),
        ),
        tooltip=[
            alt.Tooltip("Language_Display:N", title="Language"),
            alt.Tooltip("ISO_639:N", title="ISO 639"),
            alt.Tooltip("L1_Users:Q", title="L1 Speakers", format=","),
            alt.Tooltip(f"{VISIBILITY_COLUMNS['Overall']}:Q", title="Visibility", format=".2f"),
        ],
    )
    .properties(width=900, height=520)
)

scatter_chart = (scatter + hline).configure_view(stroke=None)
out_scatter = IMG_DIR / "language_scatter.png"
scatter_chart.save(str(out_scatter), scale_factor=2.0)
print(f"Saved {out_scatter}")

# ── World map ─────────────────────────────────────────────────────────────────

map_df = df.dropna(subset=["Latitude", "Longitude"]).copy()

WORLD_TOPO = "https://cdn.jsdelivr.net/npm/vega-datasets@v1.29.0/data/world-110m.json"

bg = (
    alt.Chart(alt.topo_feature(WORLD_TOPO, "countries"))
    .mark_geoshape(fill="#e4e4e4", stroke="white", strokeWidth=0.4)
    .project("naturalEarth1")
)

pts = (
    alt.Chart(map_df)
    .mark_circle(opacity=0.75, stroke="white", strokeWidth=0.2)
    .encode(
        longitude="Longitude:Q",
        latitude="Latitude:Q",
        size=alt.value(18),
        color=alt.Color(
            f"{VISIBILITY_COLUMNS['Overall']}:Q",
            scale=alt.Scale(scheme="redblue", domainMid=0, reverse=False),
            legend=alt.Legend(title="Visibility", orient="right"),
        ),
        tooltip=[
            alt.Tooltip("Language_Display:N", title="Language"),
            alt.Tooltip("ISO_639:N", title="ISO 639"),
            alt.Tooltip(f"{VISIBILITY_COLUMNS['Overall']}:Q", title="Visibility", format=".2f"),
        ],
    )
    .project("naturalEarth1")
)

map_chart = (bg + pts).properties(width=1100, height=580).configure_view(stroke=None)
out_map = IMG_DIR / "language_map.png"
map_chart.save(str(out_map), scale_factor=2.0)
print(f"Saved {out_map}")
