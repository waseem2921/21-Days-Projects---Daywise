# Day 6 - India's Climate Breakpoint

This day studies long-term climate change using temperature anomaly data and rainfall trends.

## What it shows
- Annual temperature anomaly from NASA GISS.
- India-specific temperature trend from Berkeley Earth when available.
- A change-point section that highlights when warming accelerates.
- Decade-level anomaly averages.
- Monsoon rainfall trend and a short insight card.

## Key insights
- Temperature anomalies rise sharply in the later decades.
- The climate shift becomes more obvious after the detected breakpoint.
- Decade averages show a clear acceleration in warming.
- Monsoon rainfall trends can be compared against the warming story.

## Output
- `india_os_day6_climate.png`

## Run
```powershell
& 'd:/21 Days Projects - Daywise/.venv/Scripts/python.exe' 'Day 6/day6.py'
```

## Insights discovered

- Output image: `india_os_day6_climate.png`
- Key numbers (for LinkedIn post):
- Output image: `india_os_day6_climate.png`
- Key numbers (for LinkedIn post):
	- Data source used: NASA GISS v4 — published annual means (fallback used)
	- Years covered: 1960–2023
	- Detected breakpoint year: 1990
	- Before breakpoint avg anomaly: +0.087°C
	- After breakpoint avg anomaly: +0.618°C
	- Change (after − before): +0.531°C
	- Hottest year: 2022 (+1.17°C)
	- Monsoon trend: −0.05 mm/year (r = −0.01, p = 0.939 — not significant)

These exact numbers were printed by `day6.py` when the visualisation was generated.
