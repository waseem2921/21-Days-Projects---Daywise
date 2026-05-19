# Day 4 - India's HDI from Scratch

This day builds a Human Development Index style score for Indian states using multiple indicators.

## What it shows
- A ranked HDI-style bar chart for states.
- A PCA biplot that shows which indicators drive the score.
- A correlation heatmap for the selected metrics.
- A comparison card for top and bottom performers.

## Key insights
- Kerala leads the ranking in the fallback dataset.
- School enrolment is one of the strongest drivers of the first principal component.
- States with stronger literacy, income, health, and water access cluster higher overall.
- Bihar sits at the bottom of the score range in the current dataset.

## Output
- `india_os_day4_hdi.png`

## Run
```powershell
& 'd:/21 Days Projects - Daywise/.venv/Scripts/python.exe' 'Day 4/day4.py'
```

## Insights discovered

- Output image: `india_os_day4_hdi.png`
- Key numbers (for LinkedIn post):
	- #1 state: Kerala (score: 0.927)
	- #2 state: Goa (score: 0.904)
	- #3 state: Sikkim (score: 0.792)
	- Last: Bihar (score: 0.000)
	- PC1 explains: 82.7% of variance; PC2 explains: 7.3%
	- Strongest driver of PC1: School Enrolment
	- National averages (World Bank): Life expectancy 71.7 yrs; Adult literacy ~76.3%; GDP per capita ~2347.45 USD

These values were produced by `day4.py` during the PCA and scoring steps.
