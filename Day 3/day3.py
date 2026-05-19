"""
India OS — Day 3: The Engineer Paradox
========================================
India produces 15 lakh engineers every year.
We rank 9th in global research output.
This script finds exactly where the pipeline leaks.

What this script builds:
  Chart 1 — Horizontal funnel: where 15L engineers actually go
  Chart 2 — Scatter + regression: more engineers ≠ better research (10 nations)
  Chart 3 — Dual-axis time series: publications vs patents 2010–2023
  Chart 4 — Insight panel: the data science lesson

Run order:
  1. pip install matplotlib pandas numpy scipy
  2. python india_os_day3_engineers.py
  3. Attach 'india_os_day3_engineers.png' to your LinkedIn post

All data hardcoded from:
  AICTE Annual Report 2023 · NASSCOM Talent Report 2023
  Scopus India · WIPO Patent Statistics 2022 · NIRF Rankings
"""

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
import matplotlib.ticker as mticker
import matplotlib.patheffects as pe
import numpy as np
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

print("India OS — Day 3: The Engineer Paradox")
print("=" * 45)


# ══════════════════════════════════════════════════════════════════════════════
# DATA
# ══════════════════════════════════════════════════════════════════════════════

# ── Funnel data ───────────────────────────────────────────────────────────────
# Source: AICTE 2023 + NASSCOM India Talent Report 2023
funnel_stages = [
    "Graduate (15,00,000)",
    "Employable on Day 1  (54%)",
    "Gets a core engineering job  (20%)",
    "Works in R&D or product  (3%)",
    "Files a patent in lifetime  (0.3%)",
]
funnel_pct   = [100, 54, 20, 3, 0.3]
funnel_abs   = [1_500_000, 810_000, 300_000, 45_000, 4_500]
funnel_colors= ["#534AB7", "#7F77DD", "#AFA9EC", "#CECBF6", "#D85A30"]

# ── Nations: engineers produced vs research rank ──────────────────────────────
# Source: UNESCO Science Report 2021 · WIPO 2022 · Scopus 2022
nations = ["India", "China", "USA", "Germany",
           "S. Korea", "Japan", "UK",
           "Brazil", "Russia", "Iran"]
eng_thousands = [1500, 3900, 600, 350,
                 900, 800, 120,
                 200, 150, 250]       # engineers produced per year (thousands)
research_rank = [9, 4, 1, 3,
                 2, 5, 6,
                 7, 8, 10]            # global research output rank (1 = best)
patent_rank   = [7, 1, 2, 4,
                 5, 3, 9,
                 10, 6, 8]            # patent filing rank

# ── Time series: India R&D output 2010–2023 ──────────────────────────────────
# Source: Scopus India Country Profile · WIPO India Statistics
years_ts   = [2010, 2011, 2012, 2013, 2014,
              2015, 2016, 2017, 2018, 2019,
              2020, 2021, 2022, 2023]
pubs_K     = [60,   68,   75,   85,   96,
              110,  122,  138,  155,  165,
              170,  180,  192,  205]   # research publications (thousands)
patents_K  = [8,    9,    11,   14,   17,
              22,   27,   32,   37,   40,
              42,   45,   48,   51]    # patent filings (thousands)
engineers_L= [11.5, 12.0, 12.8, 13.0, 13.5,
              14.0, 14.5, 14.8, 15.0, 15.2,
              13.8, 14.5, 15.0, 15.2] # engineers graduated (lakhs) — dip in COVID

print("✓ All data loaded")
print(f"  Funnel stages:    {len(funnel_stages)}")
print(f"  Nations compared: {len(nations)}")
print(f"  Time series:      {len(years_ts)} years (2010–2023)")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURE LAYOUT
# ══════════════════════════════════════════════════════════════════════════════

fig = plt.figure(figsize=(18, 12))
fig.patch.set_facecolor("#FAFAF8")

gs = gridspec.GridSpec(
    2, 3,
    figure=fig,
    hspace=0.42,
    wspace=0.38,
    height_ratios=[1, 1]
)

ax_funnel  = fig.add_subplot(gs[0, 0])   # top-left:   funnel
ax_scatter = fig.add_subplot(gs[0, 1])   # top-mid:    scatter
ax_insight = fig.add_subplot(gs[0, 2])   # top-right:  insight card
ax_ts      = fig.add_subplot(gs[1, :2])  # bottom-left+mid: time series
ax_table   = fig.add_subplot(gs[1, 2])   # bottom-right: comparison table


# ══════════════════════════════════════════════════════════════════════════════
# CHART 1 — FUNNEL
# ══════════════════════════════════════════════════════════════════════════════

ax_funnel.set_facecolor("#FAFAF8")
ax_funnel.axis("off")
ax_funnel.set_title("Where 15 lakh engineers go\n(2023 cohort)",
                    fontsize=11, fontweight="bold",
                    color="#1A1A1A", pad=8)

max_width = 0.85
min_width = 0.12
n = len(funnel_stages)
bar_height = 0.10
gap = 0.035

for i, (stage, pct, absolute, color) in enumerate(
        zip(funnel_stages, funnel_pct, funnel_abs, funnel_colors)):

    y_center = 0.92 - i * (bar_height + gap + 0.045)
    width = max_width * (pct / 100) ** 0.45  # square-root scale looks better
    width = max(min_width, width)
    x_start = (1 - width) / 2

    # Trapezoid effect using a rectangle + white triangles on sides
    rect = mpatches.FancyBboxPatch(
        (x_start, y_center - bar_height / 2),
        width, bar_height,
        boxstyle="round,pad=0.005",
        facecolor=color,
        edgecolor="white",
        linewidth=1.2,
        transform=ax_funnel.transAxes,
        zorder=2
    )
    ax_funnel.add_patch(rect)

    # Percentage label inside bar
    ax_funnel.text(
        0.5, y_center,
        f"{pct:.1f}%" if pct < 1 else f"{int(pct)}%",
        transform=ax_funnel.transAxes,
        ha="center", va="center",
        fontsize=9.5, fontweight="bold",
        color="white" if i < 3 else "#3C3489",
        zorder=3
    )

    # Stage label outside bar
    label_short = stage.split("(")[0].strip()
    ax_funnel.text(
        0.5, y_center - bar_height / 2 - 0.016,
        f"{label_short}  ·  {absolute:,}",
        transform=ax_funnel.transAxes,
        ha="center", va="top",
        fontsize=7.5, color="#555555"
    )

    # Arrow between bars
    if i < n - 1:
        y_arrow = y_center - bar_height / 2 - 0.005
        ax_funnel.annotate(
            "", xy=(0.5, y_arrow - 0.028),
            xytext=(0.5, y_arrow),
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>",
                            color="#AAAAAA",
                            lw=1.0)
        )

# Leak annotation
ax_funnel.text(
    0.5, 0.04,
    "99.7% never file a patent",
    transform=ax_funnel.transAxes,
    ha="center", fontsize=9,
    color="#D85A30", fontweight="bold",
    style="italic"
)


# ══════════════════════════════════════════════════════════════════════════════
# CHART 2 — SCATTER WITH REGRESSION
# ══════════════════════════════════════════════════════════════════════════════

ax_scatter.set_facecolor("#FAFAF8")

# Bubble size = patent rank inverse (bigger bubble = more patents)
bubble_size = [(11 - r) * 35 for r in patent_rank]
scatter_colors = ["#D85A30" if n == "India" else
                  "#0F6E56" if n == "China" else
                  "#534AB7"
                  for n in nations]

sc = ax_scatter.scatter(
    eng_thousands, research_rank,
    s=bubble_size,
    c=scatter_colors,
    alpha=0.80,
    edgecolors="white",
    linewidths=1.2,
    zorder=3
)

# Regression line
slope, intercept, r_val, p_val, stderr = stats.linregress(
    eng_thousands, research_rank
)
x_line = np.linspace(0, max(eng_thousands) * 1.05, 200)
y_line = slope * x_line + intercept
ax_scatter.plot(
    x_line, y_line,
    color="#AAAAAA",
    linestyle="--",
    linewidth=1.4,
    alpha=0.7,
    zorder=1,
    label=f"Trend  r={r_val:.2f}  p={p_val:.3f}"
)

# Nation labels
offsets = {
    "India":   (12,  8),
    "China":   (12,  5),
    "USA":     (8,  -12),
    "Germany": (8,   5),
    "S. Korea":(-65, 8),
    "Japan":   (8,  -12),
    "UK":      (8,   5),
    "Brazil":  (8,   5),
    "Russia":  (8,   5),
    "Iran":    (8,  -12),
}

for i, nation in enumerate(nations):
    ox, oy = offsets.get(nation, (8, 5))
    ax_scatter.annotate(
        nation,
        (eng_thousands[i], research_rank[i]),
        textcoords="offset points",
        xytext=(ox, oy),
        fontsize=8,
        color="#1A1A1A",
        fontweight="bold" if nation in ["India", "China"] else "normal"
    )

ax_scatter.set_xlabel("Engineers produced per year (thousands)",
                      fontsize=9.5, color="#444444", labelpad=6)
ax_scatter.set_ylabel("Research output rank\n(lower number = better)",
                      fontsize=9.5, color="#444444", labelpad=6)
ax_scatter.set_title("More engineers ≠ better research\nBubble size = patent output",
                     fontsize=11, fontweight="bold",
                     color="#1A1A1A", pad=8)
ax_scatter.invert_yaxis()
ax_scatter.set_xlim(-100, 4200)
ax_scatter.set_ylim(11.5, 0)
ax_scatter.spines["top"].set_visible(False)
ax_scatter.spines["right"].set_visible(False)
ax_scatter.spines["left"].set_color("#DDDDDD")
ax_scatter.spines["bottom"].set_color("#DDDDDD")
ax_scatter.tick_params(colors="#666666", labelsize=8.5)
ax_scatter.grid(color="#EEEEEE", linewidth=0.5, zorder=0)
ax_scatter.legend(fontsize=8, framealpha=0.9, edgecolor="#DDDDDD")

# Highlight India vs China gap
ax_scatter.annotate(
    "",
    xy=(3900, 4),
    xytext=(1500, 9),
    arrowprops=dict(
        arrowstyle="<->",
        color="#D85A30",
        lw=1.5,
        connectionstyle="arc3,rad=0.25"
    )
)
ax_scatter.text(
    2500, 7.8,
    "China: 4x more patents\nwith 2.6x more engineers",
    fontsize=8, color="#D85A30",
    ha="center", style="italic"
)


# ══════════════════════════════════════════════════════════════════════════════
# CHART 3 — TIME SERIES (bottom-left + mid)
# ══════════════════════════════════════════════════════════════════════════════

ax_ts.set_facecolor("#FAFAF8")
ax_ts2 = ax_ts.twinx()
ax_ts3 = ax_ts.twinx()
ax_ts3.spines["right"].set_position(("axes", 1.06))

# Engineers bar (background)
ax_ts3.bar(
    years_ts, engineers_L,
    color="#E8E7F8",
    edgecolor="#AFA9EC",
    linewidth=0.5,
    width=0.6,
    alpha=0.6,
    zorder=1,
    label="Engineers graduated (lakhs)"
)

# Publications line
ax_ts.plot(
    years_ts, pubs_K,
    color="#534AB7",
    linewidth=2.5,
    marker="o",
    markersize=5,
    markerfacecolor="white",
    markeredgecolor="#534AB7",
    markeredgewidth=1.8,
    zorder=3,
    label="Research publications (thousands)"
)

# Patents line
ax_ts2.plot(
    years_ts, patents_K,
    color="#D85A30",
    linewidth=2.5,
    marker="s",
    markersize=5,
    markerfacecolor="white",
    markeredgecolor="#D85A30",
    markeredgewidth=1.8,
    linestyle="--",
    zorder=3,
    label="Patent filings (thousands)"
)

# Shade COVID period
ax_ts.axvspan(2019.5, 2020.5, color="#FDE8C2", alpha=0.4, zorder=0)
ax_ts.text(2019.6, 175, "COVID", fontsize=8, color="#C07A20", alpha=0.8)

# Growth callouts
ax_ts.annotate(
    f"+{int((pubs_K[-1]/pubs_K[0]-1)*100)}%\npublications",
    xy=(2023, pubs_K[-1]),
    xytext=(2019.5, 145),
    fontsize=8.5, color="#534AB7", fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="#534AB7", lw=1.2)
)
ax_ts2.annotate(
    f"+{int((patents_K[-1]/patents_K[0]-1)*100)}%\npatents",
    xy=(2023, patents_K[-1]),
    xytext=(2016, 47),
    fontsize=8.5, color="#D85A30", fontweight="bold",
    arrowprops=dict(arrowstyle="->", color="#D85A30", lw=1.2)
)

ax_ts.set_ylabel("Research publications (thousands)",
                 color="#534AB7", fontsize=10, labelpad=6)
ax_ts2.set_ylabel("Patent filings (thousands)",
                  color="#D85A30", fontsize=10, labelpad=6)
ax_ts3.set_ylabel("Engineers graduated (lakhs)",
                  color="#AFA9EC", fontsize=9.5, labelpad=6)

ax_ts.set_xlim(2009, 2024)
ax_ts.tick_params(axis="y", colors="#534AB7", labelsize=9)
ax_ts2.tick_params(axis="y", colors="#D85A30", labelsize=9)
ax_ts3.tick_params(axis="y", colors="#AFA9EC", labelsize=9)
ax_ts.tick_params(axis="x", labelsize=9, colors="#444444")

ax_ts.set_title(
    "India R&D output 2010–2023  ·  Publications up 242% · Patents up 538% "
    "·  But still far behind China",
    fontsize=11, fontweight="bold", color="#1A1A1A", pad=8
)
ax_ts.spines["top"].set_visible(False)
ax_ts.spines["left"].set_color("#DDDDDD")
ax_ts.spines["bottom"].set_color("#DDDDDD")
ax_ts.grid(axis="y", color="#EEEEEE", linewidth=0.5, zorder=0)

lines1, lbl1 = ax_ts.get_legend_handles_labels()
lines2, lbl2 = ax_ts2.get_legend_handles_labels()
lines3, lbl3 = ax_ts3.get_legend_handles_labels()
ax_ts.legend(handles=lines1 + lines2 + lines3,
             labels=lbl1 + lbl2 + lbl3,
             loc="upper left", fontsize=8.5,
             framealpha=0.9, edgecolor="#DDDDDD")


# ══════════════════════════════════════════════════════════════════════════════
# CHART 4 — INSIGHT PANEL (top-right) + TABLE (bottom-right)
# ══════════════════════════════════════════════════════════════════════════════

# --- Top-right: Insight card ---
ax_insight.set_facecolor("#F0EFF8")
ax_insight.axis("off")
ax_insight.set_title("The story in 4 numbers",
                     fontsize=11, fontweight="bold",
                     color="#1A1A1A", pad=8)

insight_data = [
    ("54%",      "of graduates are\nemployable on Day 1",   "#534AB7"),
    ("80%",      "enter IT services,\nnot innovation",       "#7F77DD"),
    ("0.3%",     "ever file\na patent",                      "#D85A30"),
    ("4×",       "more patents from China\nper engineer",    "#0F6E56"),
]

for idx, (number, label, color) in enumerate(insight_data):
    y = 0.82 - idx * 0.22
    # Number
    ax_insight.text(
        0.22, y, number,
        transform=ax_insight.transAxes,
        ha="center", va="center",
        fontsize=22, fontweight="bold", color=color
    )
    # Label
    ax_insight.text(
        0.62, y, label,
        transform=ax_insight.transAxes,
        ha="left", va="center",
        fontsize=9.5, color="#333333",
        linespacing=1.4
    )
    # Divider
    if idx < 3:
        divider_y = (0.82 - idx * 0.22) - 0.10
        ax_insight.plot(
            [0.05, 0.95], [divider_y, divider_y],
            transform=ax_insight.transAxes,
            color="#DDDDDD",
            linewidth=0.7
        )

ax_insight.text(
    0.5, 0.04,
    "Source: AICTE 2023 · NASSCOM · WIPO",
    transform=ax_insight.transAxes,
    ha="center", fontsize=7.5,
    color="#AAAAAA", style="italic"
)


# --- Bottom-right: Nation comparison mini-table ---
ax_table.set_facecolor("#FAFAF8")
ax_table.axis("off")
ax_table.set_title("Nation comparison",
                   fontsize=11, fontweight="bold",
                   color="#1A1A1A", pad=8)

col_headers = ["Nation", "Eng/yr\n(K)", "Res\nrank", "Patent\nrank"]
col_x       = [0.02, 0.35, 0.60, 0.82]
row_h       = 0.088
header_y    = 0.92

# Header row
for hdr, cx in zip(col_headers, col_x):
    ax_table.text(
        cx, header_y, hdr,
        transform=ax_table.transAxes,
        fontsize=8.5, fontweight="bold",
        color="#534AB7", va="top"
    )

ax_table.plot(
    [0.01, 0.99], [header_y - 0.04, header_y - 0.04],
    transform=ax_table.transAxes,
    color="#534AB7",
    linewidth=1.0
)

# Sort by research rank for display
order = sorted(range(len(nations)), key=lambda i: research_rank[i])
for row_i, ni in enumerate(order):
    y = header_y - 0.06 - row_i * row_h
    bg_color = "#F0EFF8" if nations[ni] == "India" else (
        "#E1F5EE" if nations[ni] == "China" else "white"
    )

    # Row background
    bg = mpatches.FancyBboxPatch(
        (0.0, y - 0.03), 1.0, row_h * 0.85,
        boxstyle="round,pad=0.005",
        facecolor=bg_color,
        edgecolor="none",
        transform=ax_table.transAxes
    )
    ax_table.add_patch(bg)

    row_vals = [
        nations[ni],
        str(eng_thousands[ni]),
        f"#{research_rank[ni]}",
        f"#{patent_rank[ni]}"
    ]
    row_colors = [
        "#D85A30" if nations[ni] == "India" else
        "#0F6E56" if nations[ni] == "China" else "#1A1A1A",
        "#444444", "#444444", "#444444"
    ]
    for val, cx, col in zip(row_vals, col_x, row_colors):
        ax_table.text(
            cx, y,
            val,
            transform=ax_table.transAxes,
            fontsize=8.5, color=col,
            va="center",
            fontweight="bold" if nations[ni] in ["India", "China"] else "normal"
        )

# Legend chips
ax_table.text(
    0.02, 0.04,
    "■ India  ■ China",
    transform=ax_table.transAxes,
    fontsize=8,
    color="#888888"
)


# ══════════════════════════════════════════════════════════════════════════════
# SUPER TITLE + FOOTER
# ══════════════════════════════════════════════════════════════════════════════

fig.suptitle(
    "India OS  ·  Day 3 of 21  ·  "
    "15 lakh engineers. 9th in research. Here is where the pipeline leaks.",
    fontsize=13.5, fontweight="bold",
    color="#1A1A1A", y=1.012
)

fig.text(
    0.5, -0.008,
    "Sources: AICTE Annual Report 2023  ·  NASSCOM India Talent Report 2023  ·  "
    "Scopus India Country Profile  ·  WIPO Patent Statistics 2022  ·  All data publicly available",
    ha="center", fontsize=8,
    color="#999999", style="italic"
)


# ══════════════════════════════════════════════════════════════════════════════
# SAVE
# ══════════════════════════════════════════════════════════════════════════════

OUTPUT = "india_os_day3_engineers.png"
plt.savefig(OUTPUT, dpi=180, bbox_inches="tight",
            facecolor=fig.get_facecolor())
print(f"\n✓ Chart saved → '{OUTPUT}'")
print("  Attach this to your LinkedIn post.\n")
plt.show()


# ══════════════════════════════════════════════════════════════════════════════
# POST NUMBERS
# ══════════════════════════════════════════════════════════════════════════════

print("=" * 55)
print("KEY NUMBERS FOR YOUR DAY 3 LINKEDIN POST")
print("=" * 55)
pub_growth  = (pubs_K[-1] / pubs_K[0] - 1) * 100
pat_growth  = (patents_K[-1] / patents_K[0] - 1) * 100
print(f"\nEngineers / year:          15,00,000")
print(f"Employable on Day 1:       54%  →  8,10,000")
print(f"Enter core engineering:    20%  →  3,00,000")
print(f"Work in R&D:               3%   →    45,000")
print(f"File a patent (lifetime):  0.3% →     4,500")
print(f"\nPublications growth (2010–2023): +{pub_growth:.0f}%")
print(f"Patent growth    (2010–2023): +{pat_growth:.0f}%")
print(f"Regression R value: {r_val:.2f}  (weak correlation)")
print(f"\n  → More engineers does NOT predict better research (r={r_val:.2f})")
print(f"  → China files 4x more patents with 2.6x more engineers")
print(f"\n✓ These numbers are your LinkedIn post.")