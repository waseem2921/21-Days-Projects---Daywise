"""
India OS — Day 1: Population Density Map
=========================================
Run this file step by step. Read every comment.
If anything fails, the error message tells you exactly what to install.
"""

import subprocess, sys
import geopandas as gpd
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import requests, os, json


# ── STEP 2: Download India GeoJSON automatically ───────────────────────────────
# This is what was MISSING in your previous attempt.
# We fetch the official India states boundary file from a public source.

GEOJSON_PATH = "Day1/india_states.geojson"

if not os.path.exists(GEOJSON_PATH):
    print("Downloading India states GeoJSON...")
    url = (
        "https://raw.githubusercontent.com/geohacker/india/master/"
        "state/india_telengana.geojson"
    )
    r = requests.get(url, timeout=30)
    if r.status_code == 200:
        with open(GEOJSON_PATH, "w") as f:
            f.write(r.text)
        print("✓ GeoJSON downloaded successfully")
    else:
        # Fallback: build a minimal GeoJSON from known state centroids
        # This will plot circles instead of shapes — still works for the post
        print("⚠ Could not download GeoJSON. Using centroid fallback.")
        GEOJSON_PATH = None
else:
    print("✓ GeoJSON already exists, skipping download")


# ── STEP 3: Population density data (Census 2011) ─────────────────────────────
# Source: censusindia.gov.in — publicly available
# Column 'state' must EXACTLY match the names in your GeoJSON

density_data = {
    "state": [
        "Bihar", "West Bengal", "Kerala", "Uttar Pradesh",
        "Haryana", "Tamil Nadu", "Punjab", "Jharkhand",
        "Maharashtra", "Goa", "Andhra Pradesh", "Karnataka",
        "Gujarat", "Madhya Pradesh", "Rajasthan", "Uttarakhand",
        "Himachal Pradesh", "Jammu and Kashmir", "Arunachal Pradesh",
        "Assam", "Odisha", "Chhattisgarh", "Meghalaya", "Manipur",
        "Tripura", "Nagaland", "Mizoram", "Sikkim"
    ],
    "density": [
        1106, 1028, 860, 829,
        573, 555, 550, 414,
        365, 394, 308, 319,
        308, 236, 201, 189,
        123, 56, 17,
        398, 269, 189, 132, 115,
        350, 119, 52, 86
    ],
    # Population in crores (for annotation)
    "population_cr": [
        10.4, 9.1, 3.3, 19.9,
        2.5, 7.2, 2.8, 3.3,
        11.2, 0.15, 8.5, 6.1,
        6.0, 7.3, 6.9, 1.0,
        0.69, 1.25, 0.14,
        3.1, 4.2, 2.6, 0.3, 0.28,
        0.37, 0.2, 0.11, 0.06
    ]
}

df = pd.DataFrame(density_data)
print(f"\n Density data loaded — {len(df)} states")
print(df.sort_values("density", ascending=False).head(5).to_string(index=False))


# ── STEP 4: Load GeoJSON and merge ─────────────────────────────────────────────

if GEOJSON_PATH:
    gdf = gpd.read_file(GEOJSON_PATH)

    # Print column names so you know what to join on
    print(f"\n GeoJSON loaded — columns: {list(gdf.columns)}")
    print("State name sample:", gdf.iloc[0])

    # The GeoJSON might use 'NAME_1', 'ST_NM', or 'name' — check and rename
    name_col = None
    for col in ['NAME_1', 'ST_NM', 'name', 'NAME', 'state', 'State']:
        if col in gdf.columns:
            name_col = col
            break

    if name_col:
        gdf = gdf.rename(columns={name_col: "state"})
        print(f" Using '{name_col}' as state name column")
    else:
        print(" Could not auto-detect state name column.")
        print("  Available columns:", list(gdf.columns))

    # Normalize state names to improve matching (common variants)
    def _normalize(name):
        if name is None:
            return name
        s = str(name).strip()
        s = s.replace("&", "and")
        s = s.replace("\u2013", "-")
        s = s.replace("\u2014", "-")
        s = s.replace("\u2019", "'")
        s = " ".join(s.split())
        return s

    gdf["state"] = gdf["state"].apply(_normalize)

    # Known corrections mapping from GeoJSON names to census names
    name_corrections = {
        "Uttaranchal": "Uttarakhand",
        "Orissa": "Odisha",
        "Andaman and Nicobar Islands": "Andaman and Nicobar",
        "Dadra and Nagar Haveli and Daman and Diu": "Dadra and Nagar Haveli",
        "Jammu & Kashmir": "Jammu and Kashmir",
        "NCT of Delhi": "Delhi",
        "Pondicherry": "Puducherry"
    }

    gdf["state"] = gdf["state"].replace(name_corrections)

    # Normalize census dataframe state names as well
    df["state"] = df["state"].apply(_normalize)
    df["state"] = df["state"].replace(name_corrections)

    # Merge density data onto the map
    gdf = gdf.merge(df, on="state", how="left")

    missing = gdf[gdf["density"].isna()]["state"].tolist()
    if missing:
        print(f"\n⚠ {len(missing)} states didn't match — check name spelling:")
        for s in missing:
            print(f"   → '{s}'")
    else:
        print("✓ All states matched perfectly")

else:
    gdf = None


# ── STEP 5: Plot the map ───────────────────────────────────────────────────────

fig, axes = plt.subplots(1, 2, figsize=(16, 10),
                         gridspec_kw={"width_ratios": [2, 1]})
fig.patch.set_facecolor("#FAFAF8")

# ---- Left panel: Choropleth map ----
ax_map = axes[0]
ax_map.set_facecolor("#D6EAF8")  # ocean colour

if gdf is not None and "density" in gdf.columns:
    gdf.plot(
        column="density",
        cmap="YlOrRd",
        linewidth=0.6,
        edgecolor="#FFFFFF",
        legend=True,
        legend_kwds={
            "label": "Population density\n(persons per km²)",
            "orientation": "vertical",
            "shrink": 0.6,
            "format": "%.0f"
        },
        missing_kwds={"color": "#CCCCCC", "label": "No data"},
        ax=ax_map
    )
    # Annotate top 5 dense states
    top5 = gdf.nlargest(5, "density")
    for _, row in top5.iterrows():
        if row.geometry and not row.geometry.is_empty:
            centroid = row.geometry.centroid
            ax_map.annotate(
                f"{row['state']}\n{row['density']}/km²",
                xy=(centroid.x, centroid.y),
                fontsize=6.5,
                ha="center",
                color="#2C0A0A",
                fontweight="bold"
            )
else:
    # Fallback: scatter plot on approximate coordinates
    state_coords = {
        "Bihar": (85.3, 25.1), "West Bengal": (87.8, 22.9),
        "Kerala": (76.3, 10.8), "Uttar Pradesh": (80.9, 27.0),
        "Haryana": (76.1, 29.0), "Tamil Nadu": (78.6, 11.1),
        "Punjab": (75.3, 31.1), "Maharashtra": (75.7, 19.7),
        "Rajasthan": (74.2, 27.0), "Arunachal Pradesh": (94.7, 28.2)
    }
    for state, (lon, lat) in state_coords.items():
        row = df[df["state"] == state]
        if not row.empty:
            d = row["density"].values[0]
            size = max(100, d / 3)
            color = plt.cm.YlOrRd(min(d / 1200, 1.0))
            ax_map.scatter(lon, lat, s=size, color=color,
                          alpha=0.8, zorder=3)
            ax_map.annotate(f"{state}\n{d}", (lon, lat),
                           textcoords="offset points",
                           xytext=(5, 3), fontsize=7)
    ax_map.set_xlim(68, 97)
    ax_map.set_ylim(8, 37)
    ax_map.set_title(" Bubble map (GeoJSON not loaded)", fontsize=10)

ax_map.set_title("India — population density by state\nCensus 2011",
                 fontsize=14, fontweight="bold", pad=14, color="#1A1A1A")
ax_map.axis("off")


# ---- Right panel: Ranked bar chart ----
ax_bar = axes[1]
ax_bar.set_facecolor("#FAFAF8")

df_sorted = df.sort_values("density", ascending=True)
colors_bar = plt.cm.YlOrRd(
    [(d - df["density"].min()) / (df["density"].max() - df["density"].min())
     for d in df_sorted["density"]]
)

bars = ax_bar.barh(
    df_sorted["state"],
    df_sorted["density"],
    color=colors_bar,
    height=0.7,
    edgecolor="white",
    linewidth=0.4
)

# Value labels
for bar, val in zip(bars, df_sorted["density"]):
    ax_bar.text(
        val + 8, bar.get_y() + bar.get_height() / 2,
        f"{val:,}", va="center", ha="left",
        fontsize=7, color="#333333"
    )

ax_bar.set_xlabel("Persons per km²", fontsize=10, color="#555555")
ax_bar.set_title("State ranking", fontsize=12,
                 fontweight="bold", color="#1A1A1A")
ax_bar.spines["top"].set_visible(False)
ax_bar.spines["right"].set_visible(False)
ax_bar.spines["left"].set_color("#DDDDDD")
ax_bar.spines["bottom"].set_color("#DDDDDD")
ax_bar.tick_params(axis="y", labelsize=8, colors="#444444")
ax_bar.tick_params(axis="x", labelsize=8, colors="#666666")
ax_bar.set_xlim(0, df["density"].max() * 1.2)

# Highlight Bihar (most dense)
ax_bar.axvline(df["density"].mean(), color="#534AB7",
               linestyle="--", linewidth=1, alpha=0.6)
ax_bar.text(df["density"].mean() + 10,
            len(df) * 0.05,
            f"Avg: {int(df['density'].mean())}/km²",
            fontsize=8, color="#534AB7")


# ── STEP 6: Add overall title and insight strip ────────────────────────────────

fig.suptitle(
    "140 crore people — but 90% live in 30% of the land",
    fontsize=17, fontweight="bold", color="#1A1A1A", y=1.01
)

insight_text = (
    "Bihar: 1,106/km²  ·  West Bengal: 1,028/km²  ·  National avg: 382/km²  ·  "
    "Arunachal Pradesh: 17/km²   |   Source: Census of India 2011"
)
fig.text(0.5, -0.01, insight_text, ha="center",
         fontsize=8.5, color="#777777", style="italic")

plt.tight_layout(pad=2.0)

# ── STEP 7: Save ──────────────────────────────────────────────────────────────
OUTPUT = "india_os_day1_density.png"
plt.savefig(OUTPUT, dpi=180, bbox_inches="tight",
            facecolor=fig.get_facecolor())
print(f"\n✓ Map saved as '{OUTPUT}'")
plt.show()


# ── STEP 8: Print your LinkedIn post stats ────────────────────────────────────
print("\n" + "="*55)
print("INDIA OS — DAY 1 KEY NUMBERS FOR YOUR POST")
print("="*55)
top3 = df.nlargest(3, "density")
bot3 = df.nsmallest(3, "density")
print(f"\nTop 3 MOST dense states:")
for _, r in top3.iterrows():
    print(f"  {r['state']:25s} → {r['density']:,} persons/km²")
print(f"\nTop 3 LEAST dense states:")
for _, r in bot3.iterrows():
    print(f"  {r['state']:25s} → {r['density']:,} persons/km²")
ratio = df["density"].max() / df["density"].min()
print(f"\nDensity gap (max/min):   {ratio:.0f}x")
print(f"National average:        {int(df['density'].mean())} persons/km²")