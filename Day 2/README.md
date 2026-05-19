# Day 2 - Wealth Inequality vs Hunger

This day connects inequality, hunger, and wealth concentration in one dashboard.

## What it shows
- Gini coefficient trend from 1993 to 2021.
- Global Hunger Index trend over time.
- Top 1% wealth share growth.
- A supporting narrative about GDP growth not automatically improving welfare.

## Key insights
- Inequality keeps rising even when GDP grows.
- Hunger improves only slowly and does not move in step with wealth creation.
- The top 1% wealth share expands sharply across the time series.

## Output
- `india_os_day2_inequality.png`

## Run
```powershell
& 'd:/21 Days Projects - Daywise/.venv/Scripts/python.exe' 'Day 2/day2.py'
```

## Insights discovered

- Output image: `india_os_day2_inequality.png`
- Key numbers (for LinkedIn post):
	- Gini change: 0.318 (1993) → 0.360 (2021)  (+13.2%)
	- Top 1% wealth share: 24.0% (1991) → 40.1% (2022)  (gain +16.1 percentage points)
	- Hunger Index: 38.9 (2000) → 29.1 (2022)  (improvement 9.8 points)
	- GDP per capita growth: 5.2x since 1993 (indexed values)

These numbers were printed by `day2.py` and are formatted for quick posting.
