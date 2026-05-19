"""
India OS — Day 2: Wealth Inequality vs Hunger
===============================================
What this script does:
  - Plots India's Gini coefficient (inequality) from 1993–2021
  - Overlays Global Hunger Index scores
  - Adds Top 1% wealth share as bars
  - Saves a LinkedIn-ready image

Run order:
  1. pip install matplotlib pandas numpy
  2. python india_os_day2_inequality.py
  3. Attach 'india_os_day2_inequality.png' to your LinkedIn post

NO external data download needed — data is hardcoded from:
  World Bank WDI · Global Hunger Index · Oxfam India 2023
"""

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import numpy as np
import os

print("India OS — Day 2: Inequality vs Hunger")
print("=" * 45)


# ── STEP 1: Data ──────────────────────────────────────────────────────────────
# Source: World Bank WDI (data.worldbank.org)
# Gini coefficient: 0 = perfect equality, 1 = perfect inequality

years_gini = [1993, 1994, 1997, 2004, 2009, 2011, 2019, 2021]
gini       = [0.318, 0.320, 0.326, 0.336, 0.339, 0.353, 0.357, 0.360]

# Source: Global Hunger Index (globalhungerindex.org)
years_ghi  = [2000, 2005, 2008, 2010, 2012, 2014, 2016, 2018, 2020, 2022]
ghi        = [38.9, 37.5, 33.0, 29.2, 29.3, 28.2, 28.5, 30.9, 27.5, 29.1]

# Source: Oxfam India Inequality Report 2023
years_w    = [1991, 1995, 2000, 2005, 2010, 2015, 2018, 2020, 2022]
wealth_top1= [24.0, 25.5, 27.0, 30.0, 33.0, 37.0, 40.0, 40.5, 40.1]

# GDP per capita (World Bank) — to show growth vs welfare disconnect
years_gdp  = [1993, 1997, 2001, 2005, 2009, 2013, 2017, 2021]
gdp_index  = [100, 115, 130, 175, 240, 330, 430, 520]  # indexed to 1993=100

print("✓ Data loaded")
print(f"  Gini range:        {min(gini):.3f} → {max(gini):.3f}")
print(f"  Hunger Index:      {max(ghi):.1f} → {min(ghi):.1f} (lower is better)")
print(f"  Top 1% wealth:     {min(wealth_top1):.1f}% → {max(wealth_top1):.1f}%")


# ── STEP 2: Figure layout ─────────────────────────────────────────────────────
# Layout: big main chart on top, 3 insight panels on bottom

fig = plt.figure(figsize=(14, 11))
fig.patch.set_facecolor("#FAFAF8")

gs = gridspec.GridSpec(
    2, 3,
    figure=fig,
    height_ratios=[2.2, 1],
    hspace=0.45,
    wspace=0.35
)

ax_main = fig.add_subplot(gs[0, :])   # full-width top
ax_b1   = fig.add_subplot(gs[1, 0])   # bottom left
ax_b2   = fig.add_subplot(gs[1, 1])   # bottom centre
ax_b3   = fig.add_subplot(gs[1, 2])   # bottom right


# ── STEP 3: Main chart — triple axis ─────────────────────────────────────────
ax_main.set_facecolor("#FAFAF8")
ax2 = ax_main.twinx()   # Hunger Index
ax3 = ax_main.twinx()   # Wealth share bars
ax3.spines["right"].set_position(("axes", 1.08))

# --- Bars first (behind lines) ---
bar_width = 1.8
ax3.bar(years_w, wealth_top1,
        width=bar_width,
        color="#FDE8C2",
        edgecolor="#C07A20",
        linewidth=0.6,
        alpha=0.75,
        zorder=1,
        label="Top 1% wealth share %")

# --- Gini line ---
ax_main.plot(years_gini, gini,
             color="#534AB7",
             linewidth=2.8,
             marker="o",
             markersize=6,
             markerfacecolor="white",
             markeredgecolor="#534AB7",
             markeredgewidth=2,
             zorder=3,
             label="Gini coefficient (inequality ↑)")

# Gini annotation
for x, y in zip(years_gini, gini):
    if x in [1993, 2011, 2021]:
        ax_main.annotate(
            f"{y:.3f}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 10),
            fontsize=8,
            color="#534AB7",
            fontweight="bold",
            ha="center"
        )

# --- Hunger Index line ---
ax2.plot(years_ghi, ghi,
         color="#D85A30",
         linewidth=2.5,
         marker="s",
         markersize=5,
         markerfacecolor="white",
         markeredgecolor="#D85A30",
         markeredgewidth=1.8,
         linestyle="--",
         zorder=3,
         label="Global Hunger Index (↓ = better)")

ax2.annotate(
    f"GHI: {ghi[0]:.1f}\n(year 2000)",
    (years_ghi[0], ghi[0]),
    textcoords="offset points",
    xytext=(-35, -20),
    fontsize=8,
    color="#D85A30",
    arrowprops=dict(arrowstyle="->", color="#D85A30", lw=1)
)
ax2.annotate(
    f"GHI: {ghi[-1]:.1f}\n(2022)",
    (years_ghi[-1], ghi[-1]),
    textcoords="offset points",
    xytext=(5, 10),
    fontsize=8,
    color="#D85A30"
)

# --- Axis labels and limits ---
ax_main.set_ylabel("Gini coefficient",
                   color="#534AB7", fontsize=11, labelpad=8)
ax2.set_ylabel("Global Hunger Index score\n(lower = less hunger)",
               color="#D85A30", fontsize=10, labelpad=8)
ax3.set_ylabel("Top 1% wealth share %",
               color="#C07A20", fontsize=10, labelpad=8)

ax_main.set_ylim(0.29, 0.40)
ax2.set_ylim(20, 45)
ax3.set_ylim(0, 60)

ax_main.yaxis.set_major_formatter(mticker.FormatStrFormatter("%.3f"))
ax_main.tick_params(axis="y", colors="#534AB7", labelsize=9)
ax2.tick_params(axis="y", colors="#D85A30", labelsize=9)
ax3.tick_params(axis="y", colors="#C07A20", labelsize=9)
ax_main.tick_params(axis="x", labelsize=9, colors="#444444")

ax_main.set_xlim(1990, 2024)
ax_main.set_xticks(range(1993, 2023, 3))

# Spine styling
for spine in ax_main.spines.values():
    spine.set_color("#DDDDDD")
ax_main.spines["right"].set_visible(False)
ax_main.grid(axis="y", color="#EEEEEE", linewidth=0.6, zorder=0)

# --- Key event annotations ---
ax_main.axvline(1991, color="#888888", linestyle=":", linewidth=1, alpha=0.7)
ax_main.text(1991.3, 0.295, "Liberalisation\n1991",
             fontsize=7.5, color="#888888", va="bottom")

ax_main.axvline(2016, color="#888888", linestyle=":", linewidth=1, alpha=0.7)
ax_main.text(2016.3, 0.295, "Demonetisation\n2016",
             fontsize=7.5, color="#888888", va="bottom")

# --- Combined legend ---
lines1, labels1 = ax_main.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
bar_patch = mpatches.Patch(facecolor="#FDE8C2",
                            edgecolor="#C07A20",
                            label="Top 1% wealth share %")
ax_main.legend(
    handles=lines1 + lines2 + [bar_patch],
    loc="upper left",
    fontsize=9,
    framealpha=0.9,
    edgecolor="#DDDDDD"
)

ax_main.set_title(
    "India: GDP tripled. Inequality rose. Hunger barely moved.\n"
    "Three metrics, one uncomfortable chart.",
    fontsize=13,
    fontweight="bold",
    color="#1A1A1A",
    pad=12
)


# ── STEP 4: Bottom panel 1 — Gini change bar ─────────────────────────────────
ax_b1.set_facecolor("#FAFAF8")

categories = ["1993", "2000", "2010", "2021"]
gini_vals  = [0.318, 0.334, 0.353, 0.360]
bar_colors = ["#CECBF6", "#AFA9EC", "#7F77DD", "#534AB7"]

bars = ax_b1.bar(categories, gini_vals,
                 color=bar_colors,
                 width=0.55,
                 edgecolor="white",
                 linewidth=0.5)

for bar, val in zip(bars, gini_vals):
    ax_b1.text(
        bar.get_x() + bar.get_width() / 2,
        val + 0.001,
        f"{val:.3f}",
        ha="center", va="bottom",
        fontsize=9, fontweight="bold",
        color="#3C3489"
    )

ax_b1.set_ylim(0.30, 0.375)
ax_b1.set_ylabel("Gini coefficient", fontsize=9, color="#534AB7")
ax_b1.set_title("Inequality is rising\nconsistently", fontsize=10,
                fontweight="bold", color="#1A1A1A")
ax_b1.spines["top"].set_visible(False)
ax_b1.spines["right"].set_visible(False)
ax_b1.spines["left"].set_color("#DDDDDD")
ax_b1.spines["bottom"].set_color("#DDDDDD")
ax_b1.tick_params(colors="#555555", labelsize=9)

# Arrow showing direction
ax_b1.annotate(
    "",
    xy=(3, 0.363), xytext=(0, 0.322),
    arrowprops=dict(arrowstyle="->",
                    color="#D85A30",
                    lw=1.5,
                    connectionstyle="arc3,rad=-0.2")
)
ax_b1.text(1.5, 0.368, "+13.2%", color="#D85A30",
           fontsize=9, fontweight="bold", ha="center")


# ── STEP 5: Bottom panel 2 — Top 1% wealth share ─────────────────────────────
ax_b2.set_facecolor("#FAFAF8")

ax_b2.fill_between(years_w, wealth_top1,
                   alpha=0.25, color="#C07A20")
ax_b2.plot(years_w, wealth_top1,
           color="#C07A20", linewidth=2.2,
           marker="o", markersize=5,
           markerfacecolor="white",
           markeredgecolor="#C07A20",
           markeredgewidth=1.5)

ax_b2.axhline(50, color="#D85A30", linestyle="--",
              linewidth=1, alpha=0.5)
ax_b2.text(1991.5, 50.5, "50% threshold",
           fontsize=7.5, color="#D85A30", alpha=0.7)

ax_b2.set_ylim(18, 55)
ax_b2.set_ylabel("% of total wealth", fontsize=9, color="#C07A20")
ax_b2.set_title("Top 1% wealth share\n1991–2022", fontsize=10,
                fontweight="bold", color="#1A1A1A")
ax_b2.spines["top"].set_visible(False)
ax_b2.spines["right"].set_visible(False)
ax_b2.spines["left"].set_color("#DDDDDD")
ax_b2.spines["bottom"].set_color("#DDDDDD")
ax_b2.tick_params(colors="#555555", labelsize=8)

# Annotation for 2022
ax_b2.annotate(
    "40.1% in 2022",
    xy=(2022, 40.1),
    xytext=(2015, 48),
    fontsize=8.5,
    color="#712B13",
    fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="#712B13", lw=1.2)
)


# ── STEP 6: Bottom panel 3 — The key insight ─────────────────────────────────
ax_b3.set_facecolor("#F0EFF8")
ax_b3.axis("off")

insight_lines = [
    ("The data science lesson", 0.88, 12, "#534AB7", "bold"),
    ("", 0.80, 1, "white", "normal"),
    ("GDP is a terrible single", 0.74, 10.5, "#1A1A1A", "normal"),
    ("predictor of human welfare.", 0.65, 10.5, "#1A1A1A", "normal"),
    ("", 0.57, 1, "white", "normal"),
    ("The moment you add", 0.52, 10, "#444444", "normal"),
    ("distribution as a feature,", 0.43, 10, "#444444", "normal"),
    ("your model gets honest.", 0.34, 10, "#444444", "normal"),
    ("", 0.26, 1, "white", "normal"),
    ("Gini is that feature.", 0.18, 10.5, "#534AB7", "bold"),
]

for text, y, size, color, weight in insight_lines:
    ax_b3.text(
        0.5, y, text,
        transform=ax_b3.transAxes,
        ha="center", va="center",
        fontsize=size, color=color,
        fontweight=weight
    )

ax_b3.set_title("DS takeaway", fontsize=10,
                fontweight="bold", color="#1A1A1A")


# ── STEP 7: Footer ────────────────────────────────────────────────────────────
fig.text(
    0.5, 0.01,
    "Sources: World Bank WDI (data.worldbank.org)  ·  "
    "Global Hunger Index (globalhungerindex.org)  ·  "
    "Oxfam India Inequality Report 2023  ·  All data publicly available",
    ha="center", fontsize=8, color="#999999", style="italic"
)

fig.suptitle(
    "India OS  ·  Day 2 of 21  ·  Inequality vs Hunger",
    fontsize=10, color="#888888", y=1.002
)


# ── STEP 8: Save ──────────────────────────────────────────────────────────────
OUTPUT = "india_os_day2_inequality.png"
plt.savefig(OUTPUT, dpi=180, bbox_inches="tight",
            facecolor=fig.get_facecolor())
print(f"\n✓ Chart saved as '{OUTPUT}'")
print("  Attach this image to your LinkedIn post.\n")
plt.show()


# ── STEP 9: Print post stats ──────────────────────────────────────────────────
print("=" * 50)
print("KEY NUMBERS FOR YOUR LINKEDIN POST — DAY 2")
print("=" * 50)
print(f"\nGini change:      {gini[0]:.3f} (1993) → {gini[-1]:.3f} (2021)")
pct_change = ((gini[-1] - gini[0]) / gini[0]) * 100
print(f"% increase:       +{pct_change:.1f}%")
print(f"\nTop 1% wealth:    {wealth_top1[0]:.1f}% (1991) → {wealth_top1[-1]:.1f}% (2022)")
print(f"Gain:             +{wealth_top1[-1] - wealth_top1[0]:.1f} percentage points")
print(f"\nHunger Index:     {ghi[0]:.1f} (2000) → {ghi[-1]:.1f} (2022)")
print(f"Improvement:      {ghi[0] - ghi[-1]:.1f} points in 22 years")
print(f"\nGDP growth:       {gdp_index[-1]/gdp_index[0]:.1f}x since 1993")
print(f"\n✓ Use these numbers in your post!")